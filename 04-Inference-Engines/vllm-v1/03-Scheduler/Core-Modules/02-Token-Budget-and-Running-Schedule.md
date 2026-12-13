---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 03-Scheduler
done: true
---

# 02 · Token 进度与 RUNNING 请求预算

## 1. 核心问题与设计动机

传统推理引擎把 Prefill 与 Decode 割裂为互斥阶段：长 Prompt 的 Prefill 是计算密集型（Compute-bound），动辄独占 GPU 数十至数百毫秒，把同卡正在 Decode 的请求卡出严重毛刺；而纯 Decode 批次每请求仅算 1 个 token，处于严重的访存密集型（Memory-bound），GPU 矩阵算力大量闲置。

vLLM V1 在调度层彻底消除了“Prefill/Decode 阶段分裂”，改用统一的 `token_budget` 与进度差模型为所有 `RUNNING` 请求分配算力，让 Prefill 分块与 Decode 天然混批。本篇以 `Scheduler.running` 与调度配置为输入，止于完成 RUNNING 路径预算分配及 `_update_after_schedule()` 调度进度推进；KV 块池实现归 04，异步占位与投机采样调度归 [07 · Runtime Optimizations](../../07-Runtime-Optimizations/README.md)，完整四轮推演见 [Overview §6](../Overview.md#6-用三条请求走完四轮)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `Scheduler.__init__`、`schedule`、`_update_after_schedule` | 预算初始化、RUNNING 裁剪分配、调度后进度前推 |
| [scheduler.py (config)](../../../../repos/vllm/vllm/config/scheduler.py) | `SchedulerConfig` | 定义预算上限、`long_prefill_token_threshold` 等约束 |
| [request.py](../../../../repos/vllm/vllm/v1/request.py) | `Request` | 维护 `num_tokens`、`num_computed_tokens`、`num_in_flight_tokens` 与 `is_prefill_chunk` |

| 关键字段 / 约束 | 作用 |
| --- | --- |
| `max_num_scheduled_tokens` | 单轮 `token_budget` 起点；配置未显式指定时回退为 `max_num_batched_tokens` |
| `long_prefill_token_threshold` | 正值时封顶单条请求单步最大待算 token 数；`0` 表示不限制 |
| `max_model_len` | 单请求总长度硬边界，裁剪时需扣除 `num_sampled_tokens_per_step`（普通生成为 1） |
| `num_computed_tokens` | 调度侧乐观推进的已安排计算位置（不代表 GPU 已落盘完成） |
| `num_in_flight_tokens` | 已下发但尚未在 `update_from_output` 结算的在途 token 数 |
| `is_prefill_chunk` | 标记本轮结束后请求是否仍未追平 `num_tokens`（即仍处于分块 Prefill） |

## 3. 主干机制与关键代码

### 3.1 预算上限优先取 max_num_scheduled_tokens，未配置时回退至 max_num_batched_tokens

`Scheduler.__init__` 将运行名额与单步 token 预算固定为实例属性；每轮 `schedule()` 用 `self.max_num_scheduled_tokens` 初始化局部变量 `token_budget`。调度暂停由 `PauseState` 三态精确控制（[interface.py](../../../../repos/vllm/vllm/v1/core/sched/interface.py) L24–L35）：`UNPAUSED` 正常运行；`PAUSED_NEW` 允许排空现有 `running` 但跳过 WAITING 接纳（`schedule()` L684，且 `get_num_unfinished_requests()` 仅计 `len(self.running)`，常用于优雅排空与权重热更新/睡眠模式）；`PAUSED_ALL` 则将 `token_budget` 归零（L460–L462）并令未完成计数返回 `0`，彻底冻结整轮调度。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：__init__
# 源码范围：L109–L115（连续节选）
self.max_num_running_reqs = self.scheduler_config.max_num_seqs
self.max_num_scheduled_tokens = (
    self.scheduler_config.max_num_scheduled_tokens
    if self.scheduler_config.max_num_scheduled_tokens is not None
    else self.scheduler_config.max_num_batched_tokens
)
self.max_model_len = vllm_config.model_config.max_model_len
```

### 3.2 RUNNING 路径用统一进度差计算需求，并依次受分块阈值、剩余预算与最大长度裁剪

遍历 `self.running` 时，调度器不区分当前请求是 Prefill 还是 Decode，统一用 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 算出待补齐量（基础同步无推测下即 `num_tokens - num_computed_tokens`）。随后依次经三道裁剪：① `long_prefill_token_threshold` 截断超长分块；② 不超过剩余 `token_budget`；③ 不超过 `max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step`（L527–L532，为本步采样结果预留位置）。若裁剪结果为 `0` 则 `continue` 跳过，避免阻挡后续请求；否则经 `kv_cache_manager.allocate_slots()` 分配成功后再登记 `num_scheduled_tokens` 并扣减 `token_budget`。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L516–L523（连续节选）
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = self.scheduler_config.long_prefill_token_threshold
num_new_tokens = min(num_new_tokens, token_budget)
```

### 3.3 计划打包完毕后立即乐观推进调度进度，而非等到模型返回再改

`schedule()` 必须先用**未增加前**的 `num_computed_tokens` 构造 `SchedulerOutput`（执行器据此定位本轮输入起点），紧接着在返回前调用 `_update_after_schedule()`：把每条入选请求的 `num_computed_tokens` 与 `num_in_flight_tokens` 加上本轮计算量，更新 `is_prefill_chunk` 标记，并用新空集合替换 `finished_req_ids` / `reset_preempted_req_ids`。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_update_after_schedule
# 源码范围：L1327–L1340（连续节选）
num_scheduled_tokens = scheduler_output.num_scheduled_tokens
for req_id, num_scheduled_token in num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += num_scheduled_token
    request.num_in_flight_tokens += num_scheduled_token
    if self.defer_block_free:
        # Record the in-flight step, to fence deferred block freeing.
        request.last_sched_seq = self.sched_step_seq
    request.is_prefill_chunk = request.num_computed_tokens < (
        request.num_tokens + request.num_output_placeholders
    )
    scheduler_output.has_structured_output_requests |= (
        request.use_structured_output and not request.is_prefill_chunk
    )
```

## 4. 容易误解的点

- **`RUNNING` 请求本轮未必都会入选执行**：当排在前面的请求耗尽 `token_budget` 或某请求本轮可算量为 `0` 时，后续请求本轮不会出现在 `SchedulerOutput` 中，但仍留在 `self.running` 保持 `RUNNING` 状态。
- **`num_computed_tokens` 推进不等于 GPU 计算完成**：它记录的是调度侧已排程位置；基础同步路径下本轮 GPU 很快结算，而在流水线或异步路径下可能同时存在多批在途，由 `num_in_flight_tokens` 精确追踪未结算量。
- **`_update_after_schedule()` 末尾用 `self.finished_req_ids = set()` 而非 `.clear()`**：因为 `SchedulerOutput.finished_req_ids` 直接持有了原集合引用，调用 `.clear()` 会把刚刚发往 Worker 的清理名单原地清空。
- **中间 Prefill 分块不产出正式输出**：当 `is_prefill_chunk` 为真时，本轮仅推进 KV 状态，不触发结构化输出 bitmask，也不向入口交付新 token。

## 5. 性能视角与自测

- **Chunked Prefill + 统一 token 预算同时压低 TPOT 尾延迟并拉满 GPU 利用率**：纯 Decode 批次每步仅计算少量 token，瓶颈完全卡在读取模型权重的 HBM 带宽上（Memory-bound），Tensor Core 大量空转；将 Compute-bound 的长 Prompt 切片按剩余 `token_budget` 混入同一批 Decode，可在几乎不增加权重访存耗时的前提下大幅提升单步算术强度（Arithmetic Intensity），同时把单条长 Prefill 拆成小步长，彻底消除 Decode 用户的长尾停顿。
- **`long_prefill_token_threshold` 防止单条超长 Prompt 垄断整轮预算**：在高吞吐配置下 `max_num_batched_tokens` 常设至 4096～8192；若一条 32K Prompt 位于 `running` 前部且未设该阈值，它会单步吞光全部预算，导致排在其后的并发 Decode 请求整步饥饿。设正值上限可把长 Prefill 柔和摊平到多轮，保障在线并发的稳定 TPOT。
- **调度后立即乐观推进是异步与多批流水的结构伏笔**：把 `num_computed_tokens` 的推进放在 `schedule()` 末尾而非 `update_from_output()`，使调度器无需苦等上一批 GPU 同步回传就能算出下一批分块起点，天然兼容 [07 · Runtime Optimizations](../../07-Runtime-Optimizations/README.md) 的流水线并行与异步调度。

**自测思考：**
1. 为什么在 `max_model_len` 裁剪公式里必须多减去 `self.num_sampled_tokens_per_step`（普通生成为 1）？如果不减会发生什么越界？
2. 增大 `max_num_batched_tokens` 而同时设一个较小的 `long_prefill_token_threshold`，对高并发短请求与单条超长 Prompt 的延迟分别会产生什么影响？
3. 如果某条处于 `RUNNING` 的请求在本轮因为 `num_new_tokens == 0` 触发 `continue`，为什么源码注释说这会打破严格 FCFS？

> [!note]- 参考答案
>
> 1. **为本步即将采样出的新 token 预留位置**：模型的最大上下文位置索引上限是 `max_model_len - 1`；若本步输入直接算满到 `max_model_len`，前向结束后采样出的第 1 个新 token 会使序列总长达到 `max_model_len + 1`，不仅触发 KV 槽位或位置编码越界，还会打破“输入长度 + 本步采样数 ≤ `max_model_len`”的不变量（尤其在推测解码多 token 前瞻时更关键）。
>
> 2. **高并发短请求/Decode 获益、单条超长 Prompt TTFT 略升**：较大的 `max_num_batched_tokens` 允许单步混入更多并发短请求与 Decode token，显著拉高整卡吞吐；同时较小的 `long_prefill_token_threshold` 限制单条超长 Prompt 每轮最多切走一小块预算，虽然该长请求的 TTFT 会因分摊到更多轮次而略微增加，但彻底保护了其他并发请求的 TPOT 尾延迟不被卡顿。
>
> 3. **允许排在后面的请求越过受阻请求先占用预算**：严格 FCFS 遇到队前请求暂无法调度时应阻塞后续请求；但此处触发 `continue` 跳过当前 `num_new_tokens == 0` 的请求（如等待远端/PP 进度或 encoder 预算耗尽），直接把本轮剩余 `token_budget` 分给 `self.running` 中更靠后的低优/晚到请求，以牺牲严格顺序换取更高的 GPU 吞吐利用率。

[章节目录](../README.md) · [上一篇：Request 与调度队列](01-Request-and-Queues.md) · [下一篇：WAITING 接纳与连续批处理](03-Waiting-Admission-and-Continuous-Batching.md)
