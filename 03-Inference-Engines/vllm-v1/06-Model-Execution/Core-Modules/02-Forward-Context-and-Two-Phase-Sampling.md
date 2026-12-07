---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 06-Model-Execution
done: false
---

# 02 · ForwardContext 与两阶段采样交接

## 1. 核心问题与设计动机

准备好输入张量后，单步执行还面临三个工程痛点：
1. **模型代码污染问题**：一个 LLM 有几十层 Transformer，每层 Attention 都需要 `attn_metadata`、`slot_mapping` 和图执行模式；如果全部作为参数一层层透传进 `model.forward()`，模型定义会和引擎运行时彻底耦合。
2. **显存与算力浪费问题**：Prefill 阶段单步可能有几千个 token，但生成只需要每条请求**最后一个 token** 的词表概率；如果直接对整个 `[T, H]` 隐藏状态乘 `lm_head`（大词表 150K+），会白白爆出 GB 级瞬时 Logits 显存和无用 GEMM。
3. **CPU–GPU 隐式同步与结构化输出阻塞问题**：如果 `execute_model()` 一口气把前向、采样和 D2H 同步全做完，一方面无法把 CPU 侧的 Grammar Bitmask 计算与 GPU 模型前向重叠，另一方面一不小心在热路径触发 `.item()` / `.tolist()` 就会把异步执行流水线彻底打断。

vLLM V1 通过 **`set_forward_context()` 隐式上下文注入 + `hidden_states[logits_indices]` 末位切片 + `execute_model()` / `sample_tokens()` 两阶段解耦** 一次解决上述三个问题。本篇止于返回 `ModelRunnerOutput`；底层 Attention kernel 与采样算法分别已归入第二章与基础引擎笔记，异步占位与多批在途归第 07 章。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [uniproc_executor.py](../../../../repos/vllm/vllm/v1/executor/uniproc_executor.py) | `UniProcExecutor.execute_model`、`sample_tokens` | 单进程执行器两阶段 RPC 入口 |
| [gpu_worker.py](../../../../repos/vllm/vllm/v1/worker/gpu_worker.py) | `Worker.execute_model`、`sample_tokens` | 在 `@torch.inference_mode()` 与同步检测装饰器下委托 Runner |
| [forward_context.py](../../../../repos/vllm/vllm/forward_context.py) | `ForwardContext`、`set_forward_context` | 用上下文管理器向模型底层 Attention/编译包装器注入当前步元数据 |
| [gpu_model_runner.py](../../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `ExecuteModelState`、`execute_model`、`sample_tokens`、`_bookkeeping_sync` | 编排前向、末位 Logits 切片、暂存两阶段状态、采样与受控 D2H 同步 |

| 关键对象 / 标记 | 生命周期与作用 |
| --- | --- |
| `ForwardContext` | 单次 `with set_forward_context(...)` 期间有效，承载 `attn_metadata`、`slot_mapping`、`cudagraph_runtime_mode` 等 |
| `self.execute_model_state` (`ExecuteModelState`) | 仅存活于 `execute_model()` 返回 `None` 到紧随其后的 `sample_tokens()` 之间，消费即清空 |
| `logits_indices` | 一维 GPU 索引张量（常规路径为 `query_start_loc[1:] - 1`），精准定位每条请求的末位 token |
| `self.input_batch.prev_sampled_token_ids` | 异步调度开启时将采样结果留在 GPU 供下一步 `_prepare_input_ids()` 直接拼接，避免每步 D2H 同步 |

## 3. 主干机制与关键代码

### 3.1 `set_forward_context`：保持 `model.forward()` 干净，隐式传递批次上下文

`execute_model()` 在 `with set_forward_context(...)` 上下文内调用 `_model_forward()`。上下文管理器把 `attn_metadata`、`slot_mapping`、`batch_descriptor` 等存入全局/线程局部上下文，底层 Attention 层按需读取，模型主干只传 `input_ids` 和 `positions`：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：execute_model
# 源码范围：L4432–L4456（连续节选）
with (
    set_forward_context(
        attn_metadata,
        self.vllm_config,
        num_tokens=num_tokens_padded,
        num_tokens_across_dp=num_tokens_across_dp,
        cudagraph_runtime_mode=cudagraph_mode,
        batch_descriptor=batch_desc,
        ubatch_slices=ubatch_slices_padded,
        slot_mapping=slot_mappings,
        skip_compiled=has_encoder_input,
    ),
    record_function_or_nullcontext("gpu_model_runner: forward"),
    self.maybe_get_kv_connector_output(
        scheduler_output,
        defer_finalize=defer_kv_connector_finalize,
    ) as kv_connector_output,
):
    model_output = self._model_forward(
        input_ids=input_ids,
        positions=positions,
        intermediate_tensors=intermediate_tensors,
        inputs_embeds=inputs_embeds,
        **model_kwargs,
    )
```

注意这里同时挂接了 `maybe_get_kv_connector_output()`：如果集群启用了 PD 分离（第四章 `KVConnector`），KV 的跨机加载/保存钩子就在模型前向边界自动介入。

### 3.2 末位 Logits 切片 + 暂存 `ExecuteModelState` 并返回 `None`

模型前向返回 `[num_tokens_padded, hidden_size]` 后，立刻用 `logits_indices` 切出仅含每条请求末位 token 的 `[num_reqs, hidden_size]` 再调用 `compute_logits()`，随后打包为 `ExecuteModelState` 并返回 `None`：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：execute_model
# 源码范围：L4484–L4485（连续节选）
sample_hidden_states = hidden_states[logits_indices]
logits = self.model.compute_logits(sample_hidden_states)
```

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：execute_model
# 源码范围：L4516–L4535（连续节选）
self.execute_model_state = ExecuteModelState(
    scheduler_output,
    logits,
    spec_decode_metadata,
    spec_decode_common_attn_metadata,
    hidden_states,
    sample_hidden_states,
    aux_hidden_states,
    ec_connector_output,
    cudagraph_stats,
    slot_mappings,
)
self.kv_connector_output = kv_connector_output

# Now the batch has been launched we can wait for corrections from the
# previous model forward without breaking async scheduling.
if deferred_state_corrections_fn:
    deferred_state_corrections_fn()

return None
```

两阶段协议由状态守卫严格约束：如果上一次 `execute_model()` 返回 `None` 后没有调用 `sample_tokens()`，下一次进入 `execute_model()` 会直接抛出 `RuntimeError`（L4171–L4175）。

### 3.3 `sample_tokens` 与 `_bookkeeping_sync`：全链路唯一的显式 CPU–GPU 同步点

`EngineCore` 拿到（或等待完成）结构化输出的 `grammar_output` 后，调用 `sample_tokens(grammar_output)`：先解包并清空 `self.execute_model_state`，叠加上可选的语法掩码并调用 `self._sample()`，再进入 `_bookkeeping_sync()` 完成结果回收与本地缓存回写：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：sample_tokens
# 源码范围：L4579–L4590（连续节选）
# Clear ephemeral state.
self.execute_model_state = None

# Apply structured output bitmasks if present.
if grammar_output is not None:
    apply_grammar_bitmask(
        scheduler_output, grammar_output, self.input_batch, logits
    )

with record_function_or_nullcontext("gpu_model_runner: sample"):
    sampler_output = self._sample(logits, spec_decode_metadata)
```

`_bookkeeping_sync()` 清晰划分了**同步调度**与**异步调度**两条同步边界：
- **同步路径（`use_async_scheduling=False`）**：调用 `self._to_list(sampled_token_ids)`，触发本步**唯一一次显式 D2H 同步**；随即按 `discard_request_mask` 清空 Chunked Prefill 未完成请求的采样结果。
- **异步路径（`use_async_scheduling=True`）**：**完全不做 D2H 同步**，把 `sampled_token_ids` 留在 GPU 的 `prev_sampled_token_ids` 中（供下一步直接 GPU 内拼接到 `input_ids`），CPU 侧只往 `token_ids_cpu` 写入占位符 `-1`。

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_bookkeeping_sync
# 源码范围：L3778–L3813（连续节选）
# Get the valid generated tokens.
max_gen_len = sampled_token_ids.shape[-1]
if max_gen_len == 1:
    # No spec decode tokens.
    valid_sampled_token_ids = self._to_list(sampled_token_ids)
    # Mask out the sampled tokens that should not be sampled.
    for i in discard_sampled_tokens_req_indices:
        valid_sampled_token_ids[int(i)].clear()
...
else:
    valid_sampled_token_ids = []
    invalid_req_indices = discard_sampled_tokens_req_indices.tolist()
    invalid_req_indices_set = set(invalid_req_indices)

    # Cache the sampled tokens on the GPU and avoid CPU sync.
    if self.input_batch.prev_sampled_token_ids is None:
        assert sampled_token_ids.shape[-1] == 1
        self.input_batch.prev_sampled_token_ids = sampled_token_ids
    self.input_batch.prev_req_id_to_index = {
        req_id: i
        for i, req_id in enumerate(self.input_batch.req_ids)
        if i not in invalid_req_indices_set
    }
```

最后把新生成的 token 原地写回 `self.input_batch.token_ids_cpu` 和 `req_state.output_token_ids`（L3840–L3846），形成闭环——因此单机下一轮调度时，Scheduler **无需把刚刚生成的 token 再传回 Worker**。

## 4. 关键边界与避坑点

- **`@with_gpu_sync_check` 保护热路径**：`Worker.execute_model()` 与 `sample_tokens()` 都挂有同步检测机制；开发自定义插件或算子时，若在模型前向中途误写了 `tensor.item()` 或 `if (tensor > 0).any():`，会直接强制 `cudaStreamSynchronize`，在 `nsys` Timeline 上立刻表现为一截长长的 GPU 空转气泡。
- **为什么 Chunked Prefill 的半截请求也照常算 Logits 和采样？** `logits_indices = query_start_loc[1:] - 1` 对所有请求一视同仁，采样完再由 `discard_request_mask` 把半截请求的结果 `.clear()`（并回退随机数生成器 offset）。这样避免了在采样核里引入变长分支和重索引开销，代价极小却极大简化了张量对齐与 CUDA Graph 兼容性。
- **同步点决定可重叠窗口**：在同步模式下，整个执行链路直到 `_bookkeeping_sync()` 的 `_to_list()` 才真正阻塞等 GPU；前面从 `_update_states()`、`_prepare_inputs()` 到 `_model_forward()`、`_sample()` 全程纯异步发射。开启异步调度后，连最后这个同步也被延迟到 `AsyncGPUModelRunnerOutput` 真正被消费时触发。

## 5. 性能视角与自测

- **`hidden_states[logits_indices]` 在长 Prefill 下节省海量显存与带宽**：以词表大小 `V = 152,064`（Qwen 系列）、`BF16`、单步 Prefill `T = 4096`、`B = 4` 为例，全量算 Logits 需要 `4096 × 152064 × 2 B ≈ 1.16 GiB` 瞬时显存与庞大 GEMM；切片后只算 4 行，显存骤降至 **`1.16 MiB`**（缩减 1000 倍）。
- **两阶段执行是结构化输出零额外延迟的关键**：JSON Schema / 正则 FSM 的合法词表掩码通常在 CPU 上算；`execute_model()` 先把整张模型前向异步推到 GPU 流上后立即返回 `None`，让 CPU 趁 GPU 算 32–80 层 Transformer 的时间并行把 bitmask 算好，再调 `sample_tokens(grammar_output)` 接力采样。

**自测思考：**
1. 为什么模型前向结束后的 `compute_logits()` 一定要先用 `logits_indices` 切 `hidden_states`？
2. 为什么 vLLM V1 要把一次推理拆成 `execute_model()` 返回 `None` + `sample_tokens(grammar_output)` 两阶段，而不是在一个函数里做完？
3. 在 `GPUModelRunner` 单步执行链路里，同步调度模式与异步调度模式下的 CPU–GPU 同步点分别在哪里？

> [!note]- 参考答案
>
> 1. **避免对所有 Prefill token 计算大词表投影带来的巨额显存峰值与无效算力**：自回归生成只依赖每条请求最后一个位置的输出分布。对于 150K 级词表，如果对 `T` 个输入 token 全部过 `lm_head`，瞬时 logits 张量会达到 GiB 级，既拉高 `profile_run` 的激活峰值（直接挤占 KV 块容量），又白白消耗 Prefill 算力；先用 `logits_indices` 切成 `[num_reqs, hidden_size]` 再投影，可将这部分开销压缩几个数量级。
>
> 2. **为了把 CPU 侧结构化输出（Grammar Bitmask）计算与 GPU 模型前向并行重叠**：`execute_model()` 把整个 Transformer 前向和 `compute_logits()` 异步发射到 GPU 后立即返回 `None`，把控制权交回 `EngineCore`；`EngineCore` 趁 GPU 在后台跑前向的窗口完成或收取 CPU 侧语法掩码，再传给 `sample_tokens(grammar_output)` 叠加到 `logits` 上采样，从而隐藏语法约束带来的延迟。
>
> 3. **同步模式只在 `_bookkeeping_sync()` 的 `_to_list()` 处同步；异步模式不在 Runner 内部同步**：同步模式下，从输入准备、异步 H2D、模型前向到 `_sample()` 全程异步入队，直到 `_bookkeeping_sync()` 将 `sampled_token_ids` D2H 转为 Python list 时触发本步唯一一次显式同步。异步调度模式下，连这一步同步也取消——采样结果直接留在 GPU 的 `prev_sampled_token_ids` 供下一步拼接，封装为 `AsyncGPUModelRunnerOutput` 返回，直到下游消费时才按需等待事件完成。

[章节目录](../README.md) · [上一篇：Persistent Batch 与输入张量准备](01-Persistent-Batch-and-Input-Preparation.md) · [下一章：Runtime Optimizations](../../07-Runtime-Optimizations/README.md)
