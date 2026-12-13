---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 06-Model-Execution
done: false
---

# 01 · Persistent Batch 与输入张量准备

## 1. 核心问题与设计动机

在 Decode 密集型负载下，相邻两步之间 95% 以上的请求集合完全相同，每条请求往往只多生成 1 个新 token，偶尔多分配 1 个新 KV 块。如果像早期引擎那样每步都从调度器把完整 prompt、历史生成序列与整张 block table 重新序列化发给 Worker，再在 CPU 上从零拼装输入张量，CPU 调度与数据准备就会迅速超过 GPU 计算时间，形成典型的 **CPU-bound 气泡**。

vLLM V1 的解法是 **Persistent Batch（执行侧持久化批次） + `CpuGpuBuffer` 锁页预分配缓冲 + GPU 侧 `slot_mapping` 计算**：Worker 侧常驻 `self.requests` 与紧凑数组 `InputBatch`，每步仅消费 `SchedulerOutput` 的**差量指令**；随后率先触发 `block_table` 异步 H2D 拷贝与 CPU 数组整理重叠，最终在 GPU 上通过 Triton Kernel 一次算出所有 token 的 `slot_mapping`。本篇止于输入张量与 `logits_indices` 就绪；模型前向与两阶段采样交接归第 02 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [gpu_model_runner.py](../../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `_update_states`、`_prepare_inputs`、`_prepare_input_ids` | 消费调度差量更新持久化状态、组装输入与位置、触发 H2D 与槽位映射 |
| [gpu_input_batch.py](../../../../repos/vllm/vllm/v1/worker/gpu_input_batch.py) | `CachedRequestState`、`InputBatch`、`condense` | 保存单请求完整缓存、维护连续批次数组并压缩退场请求留下的空洞 |
| [block_table.py](../../../../repos/vllm/vllm/v1/worker/block_table.py) | `BlockTable`、`append_row`、`compute_slot_mapping`、`_compute_slot_mapping_kernel` | 增量维护请求物理块表，并在 GPU 上计算每个 token 的物理 KV 槽位 |
| [v1/utils.py](../../../../repos/vllm/vllm/v1/utils.py) | `CpuGpuBuffer`、`copy_to_gpu` | 预分配 Pinned CPU Tensor、GPU Tensor 与共享内存 NumPy 视图 |

| 核心属性 / 缓冲 | 生命周期与作用 |
| --- | --- |
| `self.requests` (`dict[req_id, CachedRequestState]`) | 保存所有未完成请求（含暂时未调度或被抢占请求）的 token 序列、采样参数与块表 |
| `self.input_batch` (`InputBatch`) | 仅保存**当前步参与计算**的请求，映射到连续行号 `0..num_reqs-1` |
| `input_batch.token_ids_cpu` `[max_reqs, max_model_len]` | 预分配二维 CPU 数组，原地存放各请求的完整 token 序列 |
| `CpuGpuBuffer`（`input_ids` / `query_start_loc` / `block_table` 等） | 启动期一次性按上限分配，运行期零 `malloc`、以 `non_blocking=True` 异步拷贝 |
| `discard_request_mask` | 标记本轮仍处于 Chunked Prefill 中途、不应产出有效采样 token 的请求 |

## 3. 主干机制与关键代码

### 3.1 `_update_states`：用差量指令维护持久化批次，并压缩空洞

每步开始时，`_update_states()` 只做四件增量操作：① 清理已完成请求；② 将本轮未调度请求移出 `input_batch`（但保留在 `self.requests` 中以便后续恢复）；③ 登记新请求或为存量请求增量 `append_row` 新块；④ 调用 `condense()` 把尾部活跃请求搬到前面空槽，保证活跃行号始终紧凑在 `[0, num_reqs)`：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_update_states
# 源码范围：L1238–L1254（连续节选）
scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
cached_req_ids = self.input_batch.req_id_to_index.keys()
resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids
unscheduled_req_ids = cached_req_ids - (scheduled_req_ids - resumed_req_ids)
for req_id in unscheduled_req_ids:
    self.input_batch.remove_request(req_id)
```

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_update_states
# 源码范围：L1471–L1475（连续节选）
# Update the persistent batch.
self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
if new_block_ids is not None:
    self.input_batch.block_table.append_row(new_block_ids, req_index)
```

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_update_states
# 源码范围：L1509–L1520（连续节选）
# Add the new or resumed requests to the persistent batch.
# The smaller empty indices are filled first.
for request in reqs_to_add:
    self.input_batch.add_request(request)
    self.input_batch.update_req_spec_token_ids(request, scheduled_spec_tokens)

# Condense the batched states if there are gaps left by removed requests
self.input_batch.condense()
# Allow attention backend to reorder the batch, potentially
self._may_reorder_batch(scheduler_output)
# Refresh batch metadata with any pending updates.
self.input_batch.refresh_metadata()
```

其中 `condense()` 仅在“退场请求数 > 新加入请求数”留下空槽时触发，把最大活跃索引处的请求直接挪入最小空索引，避免整张二维表平移。

### 3.2 变长扁平化（Ragged Tensor）、`CpuGpuBuffer` 与 `_prepare_inputs`

教科书里常把批次张量写成规整三维 `[B, S, H]`，但真实在线 Serving 里同一 Batch 内各请求长度悬殊，且 Chunked Prefill（一次几百 token）与 Decode（一次 1 token）混在同一轮执行。如果强行按最长请求补零到 `[B, S_max, H]`，大量零位会白白浪费 GEMM 算力、显存与 Attention 读写。

vLLM V1 执行侧全面采用 **无 Padding 扁平化表示（Ragged / Varlen Tensor）**：把当前步所有请求被调度的 token 首位相接拼成一条一维流 **`[total_num_scheduled_tokens]`**（隐藏层为 `[total_tokens, H]`），再用前缀和数组 **`query_start_loc`（即 FlashAttention 的 `cu_seqlens_q`）** 标出每条请求的起止边界——例如 3 条请求分别调度 `[2, 5, 3]` 个 token，则 `total_tokens = 10`、`query_start_loc = [0, 2, 7, 10]`，彻底消除序列间补零浪费。

所有热点缓冲均封装为 `CpuGpuBuffer`：初始化时一次性分配 `pin_memory=True` 的 CPU Tensor、对应 GPU Tensor 与零拷贝 `self.np` 视图，运行期拷贝只需异步 DMA：

```python
# 文件：vllm/v1/utils.py
# 类：CpuGpuBuffer
# 函数：copy_to_gpu
# 源码范围：L139–L142（连续节选）
def copy_to_gpu(self, n: int | None = None) -> torch.Tensor:
    if n is None:
        return self.gpu.copy_(self.cpu, non_blocking=True)
    return self.gpu[:n].copy_(self.cpu[:n], non_blocking=True)
```

进入 `_prepare_inputs()` 后，**第一行就发起 `block_table` 的异步 H2D 拷贝**，让 PCIe 传输与紧随其后的 CPU 索引计算并行；同时用 `torch.index_select` 从二维 `token_ids_cpu` 一次性抽取出本步扁平化的 `input_ids`，并用 `query_start_loc[1:] - 1` 标出每条请求的末位 token 索引 `logits_indices`：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_prepare_inputs
# 源码范围：L1977–L2024（连续节选）
# OPTIMIZATION: Start copying the block table first.
# This way, we can overlap the copy with the following CPU operations.
self.input_batch.block_table.commit_block_table(num_reqs)

# Get request indices.
# E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

# cu_num_tokens: [2, 5, 3] -> [2, 7, 10]
# self.query_pos.np[:10]: [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
cu_num_tokens = self._get_cumsum_and_arange(
    num_scheduled_tokens, self.query_pos.np
)

# Get positions.
positions_np = (
    self.input_batch.num_computed_tokens_cpu[req_indices]
    + self.query_pos.np[: cu_num_tokens[-1]]
)
...
token_indices = (
    positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
)
token_indices_tensor = torch.from_numpy(token_indices)

torch.index_select(
    self.input_batch.token_ids_cpu_tensor.flatten(),
    0,
    token_indices_tensor,
    out=self.input_ids.cpu[:total_num_scheduled_tokens],
)
```

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_prepare_inputs
# 源码范围：L2188–L2209（连续节选）
self.positions[:total_num_scheduled_tokens] = (
    self.num_computed_tokens[req_indices_gpu].to(torch.int64)
    + self.query_pos.gpu[:total_num_scheduled_tokens]
)
self.seq_lens[:num_reqs] = (
    self.num_computed_tokens[:num_reqs] + num_scheduled_tokens_gpu
)
self.seq_lens[num_reqs:].fill_(0)

self.input_batch.block_table.compute_slot_mapping(
    num_reqs,
    self.query_start_loc.gpu[: num_reqs + 1],
    self.positions[:total_num_scheduled_tokens],
)

# Copy the tensors to the GPU.
self._prepare_input_ids(
    scheduler_output,
    num_reqs,
    total_num_scheduled_tokens,
    cu_num_tokens,
)
```

### 3.3 `_compute_slot_mapping_kernel`：在 GPU 上并行计算槽位映射并补齐 Padding

`compute_slot_mapping()` 启动 `num_reqs + 1` 个 Triton Program：前 `num_reqs` 个按请求并行，根据 `pos` 查表得出 `block_number * block_size + slot_offset`；最后一个 Program 负责把 `[num_tokens, max_num_tokens)` 填充为 `PAD_SLOT_ID`（`-1`），防止 CUDA Graph 重放时 padding 槽位覆写合法 KV：

```python
# 文件：vllm/v1/worker/block_table.py
# 类：无（Triton Kernel）
# 函数：_compute_slot_mapping_kernel
# 源码范围：L410–L442（连续节选）
start_idx = tl.load(query_start_loc_ptr + req_idx).to(tl.int64)
end_idx = tl.load(query_start_loc_ptr + req_idx + 1).to(tl.int64)

virtual_block_size = KV_CACHE_BLOCK_SIZE * TOTAL_CP_WORLD_SIZE
row_offset = req_idx * block_table_stride
for i in range(start_idx, end_idx, BLOCK_SIZE):
    offsets = i + tl.arange(0, BLOCK_SIZE)
    mask = offsets < end_idx
    pos = tl.load(positions_ptr + offsets, mask=mask, other=0)
    virtual_block_indices = pos // virtual_block_size
    virtual_block_offsets = pos - virtual_block_indices * virtual_block_size
    ...
    block_indices = (
        virtual_block_indices * BLOCKS_PER_KV_BLOCK
        + local_block_offsets // block_size
    )
    block_numbers = tl.load(
        block_table_ptr + row_offset + block_indices,
        mask=mask & is_local,
        other=0,
    ).to(tl.int64)
    slot_offsets = local_block_offsets % block_size
    slot_ids = block_numbers * block_size + slot_offsets
    slot_ids = tl.where(is_local, slot_ids, PAD_ID)
    tl.store(slot_mapping_ptr + offsets, slot_ids, mask=mask)
```

## 4. `slot_mapping` 手工推演与避坑点

设固定配置 `block_size = 16`（单卡 `TOTAL_CP_WORLD_SIZE = 1`，`BLOCKS_PER_KV_BLOCK = 1`），当前步混合调度 2 条请求：

- **Req 0（Chunked Prefill）**：已算 `num_computed = 14`，本步调度 `3` 个 token（逻辑位置 `pos = 14, 15, 16`），物理块表 `block_table[0] = [5, 9]`。
- **Req 1（Decode）**：已算 `num_computed = 33`，本步调度 `1` 个 token（逻辑位置 `pos = 33`），物理块表 `block_table[1] = [2, 7, 11]`。

```text
扁平化批次（total_num_scheduled_tokens = 4）：
  query_start_loc = [0, 3, 4]        → logits_indices = [2, 3]
  positions       = [14, 15, 16, 33]

按 slot_id = block_table[req_idx][pos // 16] * 16 + (pos % 16) 计算：
  token 0 (Req 0, pos=14): block_idx=0 → phys_block=5  → slot = 5*16 + 14  = 94
  token 1 (Req 0, pos=15): block_idx=0 → phys_block=5  → slot = 5*16 + 15  = 95
  token 2 (Req 0, pos=16): block_idx=1 → phys_block=9  → slot = 9*16 + 0   = 144  (跨块!)
  token 3 (Req 1, pos=33): block_idx=2 → phys_block=11 → slot = 11*16 + 1  = 177

最终 slot_mapping[:4] = [94, 95, 144, 177]，其余 [4:max_tokens] 填 PAD_SLOT_ID (-1)
```

**容易踩坑的边界：**
- **Persistent Batch 依赖请求局部性**：正如代码注释提醒，若每步调度完全交替的两组不相交请求，频繁 `remove_request` / `add_request` 会让差量优化退化为全量重建。
- **未调度请求 ≠ 已完成请求**：被抢占或本轮因预算不足未排上的请求只会移出 `input_batch`，不会从 `self.requests` 删除；但恢复时若来自抢占，需要用调度器新给的 `new_block_ids` **覆盖**而非 `extend` 原块表。
- **单步内允许跨物理块**：上例中 Req 0 在同一轮里跨过了第 0 块与第 1 块，因为 `slot_mapping` 按 token 逐位查表，完全不要求单个 chunk 的物理块连续。

## 5. 性能视角与自测

- **用“静态大数组 + 差量原地写”彻底消除热路径内存分配**：整个 `_prepare_inputs()` 几乎没有动态张量分配，全是预分配 `CpuGpuBuffer` 的切片原地写入，把每步 CPU 准备压到百微秒量级。
- **先发 `commit_block_table()` 再做 CPU 计算**：典型的 H2D 与 CPU 流水重叠手法——`block_table` 在所有输入中字节数相对较大，提早提交 DMA 拷贝，等 CPU 算完 `req_indices` 与 `index_select` 时，`block_table` 已在 GPU 就绪供 `_compute_slot_mapping_kernel` 使用。

**自测思考：**
1. 为什么 vLLM V1 还要同时维护 `self.requests` 和 `self.input_batch`，不能只留一个？
2. `_prepare_inputs()` 为什么要把 `commit_block_table(num_reqs)` 放在函数最开头，而不是和 `input_ids` 一起在末尾拷贝？
3. 在 `_compute_slot_mapping_kernel` 里，为什么还要多起 1 个额外的 Program 把 `[num_tokens, max_num_tokens)` 写成 `PAD_SLOT_ID`？

> [!note]- 参考答案
>
> 1. **分离“生命周期缓存”与“当前步紧凑执行视图”**：`self.requests` 按 `req_id` 保存所有在途请求（包含本轮未排上或被抢占等待恢复的请求），避免调度器反复重传 prompt 和采样配置；而 `self.input_batch` 必须是 `[0, num_reqs)` 连续无空洞的紧凑数组，才能被 GPU kernel 和批量拷贝直接切片消费。
>
> 2. **用 CPU 数组准备时间掩盖 `block_table` 的 PCIe H2D 传输延迟**：`block_table` 在 `_update_states()` 结束时就已更新完毕，不依赖后续的 `req_indices` 或 `positions` 计算。把它放在 `_prepare_inputs()` 第一行以 `non_blocking=True` 提前发射，DMA 拷贝就能与后面的 `np.repeat`、`torch.index_select` 并行重叠，等走到 GPU Triton 算 `slot_mapping` 时数据已经落位。
>
> 3. **防止 CUDA Graph 重放或 Padding Token 污染合法物理 KV 槽位**：开启 CUDA Graph 时，输入张量会被 pad 到固定的捕获长度（`num_tokens_padded > num_tokens`）。如果不把尾部无效位置的 `slot_mapping` 显式填成 `PAD_SLOT_ID`（`-1`，写缓存算子遇到 `-1` 会跳过写入），残留的旧槽位号或 `0` 会导致 padding token 把第 0 号物理块里的真实 KV 覆写掉，引发隐蔽的精度崩坏。

[章节目录](../README.md) · [返回 Overview](../Overview.md) · [下一篇：ForwardContext 与两阶段采样交接](02-Forward-Context-and-Two-Phase-Sampling.md)
