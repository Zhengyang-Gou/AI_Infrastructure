---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 07-Runtime-Optimizations
done: true
---

# 02 · 异步调度、输出占位与抢占 Stale Output

## 1. 核心问题与设计动机

同步调度（`async_scheduling=False`）下，每一步必须等 GPU 采样出新 token 并 D2H 回传给 CPU 的 `update_from_output()` 后，请求才会增加 `num_tokens`，下一轮 `schedule()` 才能看到“还有 1 个新位置待算”——CPU 调度与 GPU 执行严格串行，在大卡小模型高并发下形成明显的步间 CPU 气泡（Scheduling Bubble）。

`AsyncScheduler` 通过**输出占位（`num_output_placeholders`）**打破这条串行依赖：在真实采样结果返回前，调度器乐观假设上一轮已经产出了预期数量的 token，从而立即规划下一轮前向，让 CPU 调度完全隐藏在 GPU 计算背后。但异步重叠也带来了三个极其棘手的边界竞态：
1. **多排一步风险**：真实输出还没回来，如何避免请求已达 `max_tokens` 却仍被多安排一轮前向？
2. **Prefix Cache 过早注册风险**：真实 token ID 尚未落地，不能把尚未填值的占位块写进前缀缓存。
3. **抢占与在途输出竞态（Stale Output）**：第 $t$ 步前向还在 GPU 跑着，第 $t+1$ 步就因 KV 紧张把请求 $R$ 抢占并清零了进度；随后第 $t$ 步的陈旧输出（Stale Output）迟到返回——直接丢掉会扰乱投机采样接受统计甚至造成数据不一致，直接结算又会把刚清零的 `num_output_placeholders` 减成负数或错乱推进恢复后的进度！

本篇完整拆解 `AsyncScheduler` 的占位结算契约，以及基类 `Scheduler` 为异步调度埋下的提前停排、PP 节拍限制与 **Stale Output 保护状态机**。`batch_queue` 配对收取见 [01 · Batch Queue 与多批在途](01-Batch-Queue.md)，投机采样本身见 [03 · 投机采样调度](03-Speculative-Decoding-Scheduling.md)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [async_scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/async_scheduler.py) | `AsyncScheduler._update_after_schedule`、`_update_request_with_output` | 调度后追加输出占位与草稿占位；返回后扣减占位并延迟提交 `cache_blocks` |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `schedule`（L488–L508、L713–L722） | 达 `max_tokens` 提前停排、V2+PP 节拍门控、未排空可交付陈旧输出时暂缓恢复 |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `_preempt_request`（L1297–L1308）、`update_from_output`（L1736–L1784） | 抢占时标记陈旧在途量与丢弃模式；返回时锁步排空并屏蔽进度/占位回扣 |

| 关键字段 | 含义与作用 |
| --- | --- |
| `num_output_placeholders` | 已预期产出但尚未收到真实 token ID 的输出占位数量 |
| `num_in_flight_tokens` | 已下发给 GPU 但尚未在 `update_from_output` 结算的输入 token 总数（含陈旧份额） |
| `num_stale_output_tokens` | 被抢占瞬间冻结记录的“旧在途 token 数”，用于识别并逐批排空抢占前发出的结果 |
| `drop_stale_output` | 布尔模式：`False`（常规抢占）照常交付迟到 token 但禁改计数器；`True`（`reset_prefix_cache` / `requires_kv_delivery`）直接丢弃迟到结果 |
| `next_decode_eligible_step` | V2+PP+Async 下限制同一请求两次 Decode 至少间隔 `pp_size` 步的节拍门槛 |

## 3. 主干机制与关键代码

### 3.1 调度后乐观记占位、结果返回后扣占位并补写前缀缓存

`AsyncScheduler._update_after_schedule()` 在调用父类推进 `num_computed_tokens` 与 `num_in_flight_tokens` 后，对**已完成 Prefill**（`not request.is_prefill_chunk`）的每条请求做三件事：
1. 将 `num_output_placeholders` 增加 `num_sampled_tokens_per_step + cur_num_spec_tokens`；下一轮 RUNNING 需求公式 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 立刻就能看到待算的新位置。
2. 将 `request.spec_token_ids` 设为 `[-1] * num_spec_tokens_to_schedule` 占位符，真实草稿 token ID 留给 Worker 侧在 GPU 内直接衔接。
3. 在 MRV2 下设置 `request.next_decode_eligible_step = self.current_step + self.pp_size`，确保同一条请求在 PP 流水环中的两次 Decode 间距与 Worker 侧采样广播环形槽位对齐。

当异步结果回到 `_update_request_with_output()` 时，先由父类追加真实 token 并判停，再按非陈旧路径扣减 `num_output_placeholders`，并调用 `kv_cache_manager.cache_blocks(request, num_computed_tokens - num_output_placeholders)`——只把**已有真实 token ID** 的前缀注册进 Prefix Cache，绝不缓存未知占位块。

```python
# 文件：vllm/v1/core/sched/async_scheduler.py
# 类：AsyncScheduler
# 函数：_update_after_schedule
# 源码范围：L19–L49（连续节选）
def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
    super()._update_after_schedule(scheduler_output)
    spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
    # Use the latest num of scheduled draft tokens in next step as placeholder.
    self._spec_token_placeholders = [
        -1
    ] * scheduler_output.num_spec_tokens_to_schedule
    for req_id in scheduler_output.num_scheduled_tokens:
        request = self.requests[req_id]
        if request.is_prefill_chunk:
            continue

        scheduler_output.pending_structured_output_tokens |= (
            request.use_structured_output and request.num_output_placeholders > 0
        )
        # The request will generate num_sampled_tokens_per_step new tokens
        # plus num_spec_tokens in this scheduling step. Diffusion has no AR
        # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
        # (spec) tokens.
        cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
        request.num_output_placeholders += (
            self.num_sampled_tokens_per_step + cur_num_spec_tokens
        )
        # Add placeholders for the new draft/spec tokens.
        # We will update the actual spec token ids in the worker process.
        request.spec_token_ids = self._spec_token_placeholders

        if self.use_v2_model_runner:
            # Set the next step index in which this request is eligible to be
            # scheduled for decode (for PP microbatching).
            request.next_decode_eligible_step = self.current_step + self.pp_size
```

```python
# 文件：vllm/v1/core/sched/async_scheduler.py
# 类：AsyncScheduler
# 函数：_update_request_with_output
# 源码范围：L51–L70（连续节选）
def _update_request_with_output(
    self, request: Request, new_token_ids: list[int], is_stale: bool = False
) -> tuple[list[int], bool]:
    status_before_update = request.status
    new_token_ids, stopped = super()._update_request_with_output(
        request, new_token_ids
    )

    # Placeholders were zeroed at preemption; a stale delivery must not
    # decrement them (it would underflow).
    if not is_stale:
        request.num_output_placeholders -= len(new_token_ids)
        assert request.num_output_placeholders >= 0

    # Cache the new tokens. Preempted requests should be skipped.
    if status_before_update == RequestStatus.RUNNING:
        self.kv_cache_manager.cache_blocks(
            request, request.num_computed_tokens - request.num_output_placeholders
        )
    return new_token_ids, stopped
```

### 3.2 基类 RUNNING 路径的两道异步护栏：防多排一步与 PP 节拍门控

在 `Scheduler.schedule()` 遍历 `self.running` 的最开头，针对异步调度先做两项 `continue` 拦截：

1. **达 `max_tokens` 保守提前停排（L488–L502）**：即使上一轮所有投机草稿全被拒绝，单步也至少会产 1 个确定 token；因此扣除草稿占位 `(num_output_placeholders - 1)` 后，若 `(num_computed_tokens + 1) - (num_output_placeholders - 1) >= num_prompt_tokens + max_tokens`，说明上一批在途工作已经必然触发长度上限，本轮直接跳过，避免浪费整步前向（也不调度残缺草稿以免破坏 Uniform Decode CUDA Graph）。
2. **PP 节拍门控（L504–L508）**：`self.current_step < request.next_decode_eligible_step` 时跳过本轮。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L488–L508（连续节选）
if (
    request.num_output_placeholders > 0
    # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
    # Since output placeholders are also included in the computed tokens
    # count, we subtract (num_output_placeholders - 1) to remove any draft
    # tokens, so that we can be sure no further steps are needed even if
    # they are all rejected.
    and request.num_computed_tokens + 2 - request.num_output_placeholders
    >= request.num_prompt_tokens + request.max_tokens
):
    # Async scheduling: Avoid scheduling an extra step when we are sure that
    # the previous step has reached request.max_tokens. We don't schedule
    # partial draft tokens since this prevents uniform decode optimizations.
    req_index += 1
    continue

if self.current_step < request.next_decode_eligible_step:
    # V2+PP+async: enforce `pp_size` steps between same-req decodes
    # to match worker-side sampled-tokens broadcast slot ring cadence.
    req_index += 1
    continue
```

### 3.3 异步抢占 Stale Output 状态机：冻结、挡重入、锁步排空

异步场景下，一条请求被 `_preempt_request()` 抢占时，它上一轮下发的 GPU 前向可能**仍在流水线中尚未返回**。vLLM V1 用一套四步闭环精确隔离新旧状态：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant G as GPU (Batch t 在途)
    S->>G: Step t 下发 R (in_flight += 1, placeholders += 1)
    Note over S: Step t+1 KV 不足，触发 _preempt_request(R)
    S->>S: num_computed=0, placeholders=0<br/>num_stale_output_tokens = num_in_flight_tokens (=1)<br/>drop_stale_output = False (常规抢占)
    Note over S: Step t+2 显存宽松，WAITING 扫到 R
    S->>S: 检测到 num_stale > 0 且 not drop_stale:<br/>暂存 skipped_waiting，禁止提前恢复！
    G-->>S: Batch t 结果返回 update_from_output()
    S->>S: output_is_stale = True<br/>num_in_flight -= 1, num_stale -= 1 (=0)<br/>跳过 spec 拒绝回扣与 placeholder 扣减<br/>正常追加 token 到 _all_token_ids 并交付用户
    Note over S: Step t+3 num_stale == 0，R 安全恢复重算
```

1. **抢占冻结（`_preempt_request`，L1304–L1308）**：将 `num_computed_tokens` 与 `num_output_placeholders` 归零，同时把当前 `num_in_flight_tokens` 赋值给 `request.num_stale_output_tokens`（注意是赋值而非累加，因为 `num_in_flight_tokens` 已包含此前未排空的陈旧份额）。若此前已有未排空的 `drop` 模式份额，则保持 `drop_stale_output=True` 防止被覆写。
2. **阻止可交付陈旧输出未排空前恢复（`schedule()` WAITING 路径，L713–L722）**：常规抢占采用 **deliver 模式**（`drop_stale_output=False`，不丢弃已经在 GPU 算好的合法 token，以免打乱投机采样接受率）。但只要 `num_stale_output_tokens > 0`，绝不允许该请求提前恢复接纳——否则恢复后的新步会重新采样同一个位置，随后旧步返回又把同一位置的 token 塞进来，造成重复与乱序！因此把它暂挂进 `step_skipped_waiting`，最多等一个流水深度排空即可。
3. **强制丢弃模式（`drop_stale_output=True`）**：仅用于两种特殊场景——`reset_prefix_cache(reset_running_requests=True)`（需要同一步立刻抢占并同一步恢复重算，见 L2443）以及 `requires_kv_delivery` 的外部 KVConnector（L620）。既然允许立刻重算同一位置，迟到的旧结果在 `update_from_output` 中直接 `continue` 丢弃（L1758–L1759）。
4. **锁步排空与免疫回扣（`update_from_output`，L1736–L1784）**：在途结果返回时同步扣减 `num_in_flight_tokens` 和 `num_stale_output_tokens`；只要 `output_is_stale=True`，就会**跳过投机拒绝回扣**（L1780）并向 `AsyncScheduler._update_request_with_output(..., is_stale=True)` 透传标记，禁止扣减已归零的 `num_output_placeholders`（防止断言下溢），也不会对 `PREEMPTED` 状态的请求误调 `cache_blocks()`（`async_scheduler.py` L66）。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_preempt_request
# 源码范围：L1297–L1308（连续节选）
# Async scheduling: mark all in-flight output as stale. Its tokens are
# still delivered on return (dropping them would perturb spec-decode
# acceptance) but must not mutate the reset counters; each step drains
# its share in update_from_output. num_in_flight_tokens already
# includes any undrained stale share, so assign rather than accumulate.
# An undrained drop-mode share stays dropped: its positions have
# already been resampled.
request.drop_stale_output = drop_stale_output or (
    request.drop_stale_output and request.num_stale_output_tokens > 0
)
request.num_stale_output_tokens = request.num_in_flight_tokens
request.num_output_placeholders = 0
```

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L713–L722（连续节选）
if (
    request.num_stale_output_tokens > 0
    and not request.drop_stale_output
):
    # Deliverable stale output still in flight: resuming now
    # could resample a position that output later delivers.
    # It drains within the pipeline depth.
    request_queue.pop_request()
    step_skipped_waiting.prepend_request(request)
    continue
```

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：update_from_output
# 源码范围：L1736–L1759（连续节选）
output_is_stale = False
if request is not None:
    request.num_in_flight_tokens -= num_tokens_scheduled
    # Drain any stale share (see _preempt_request) in lockstep.
    if request.num_stale_output_tokens > 0:
        output_is_stale = True
        request.num_stale_output_tokens -= num_tokens_scheduled
        assert request.num_stale_output_tokens >= 0
if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
    # skip failed or rescheduled requests from KV load failure
    continue
if request is None or request.is_finished():
    # The request is already finished. This can happen if the
    # request is aborted while the model is executing it (e.g.,
    # in pipeline parallelism or in async scheduling).
    # NOTE(Kuntai): When delay_free_blocks=True (for async KV
    # cache transfer in KV connector), the aborted request will not
    # be set to None (in order to finish async KV transfer).
    # In this case, we use is_finished() to check.
    continue

# Drop-mode stale output (same-step resume) is discarded entirely.
if output_is_stale and request.drop_stale_output:
    continue
```

## 4. 容易误解的点

- **陈旧输出（Stale Output）不是“无效/错误输出”**：在常规显存抢占下，上一批在途 GPU 计算产出的 token 数学上完全合法，因此选择 `drop_stale_output=False` 照常追加到 `_all_token_ids` 并流式交付给用户；只是它对应的 KV 块已被抢占释放、计数器已重置，所以不能再去扣减 `num_computed_tokens` 和 `num_output_placeholders`。
- **迟到结果还可能让 `PREEMPTED` 请求直接判停结束**：如果抢占前那批在途结果恰好采出了 EOS 或撞到 `max_tokens`，`update_from_output()` L1904–L1907 会把该请求归入 `stopped_preempted_reqs`，从 `self.waiting` / `self.skipped_waiting` 中直接移除收尾，根本不用再重算恢复！
- **如果陈旧输出还没排空就释放了物理块，正在执行的 GPU 会不会踩到新请求？**：单机本地 GPU 执行在同一个 CUDA Stream 上按提交顺序串行，新批次的写入天然排在旧批次之后；只有引入独立流的外部 `KVConnector` Consumer 时才可能乱序，因此由 [01 · KVConnector 与 PD 分离调度器状态机](../../../../05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/01-KVConnector-and-PD-Scheduler-State-Machine.md#35-多批在途下的-defer_block_free-栅栏与-cow-延迟释放) 的 `defer_block_free` 栅栏兜底。

## 5. 性能视角与自测

- **Zero-Overhead 调度重叠**：通过 `num_output_placeholders` 把调度器推进与 GPU 采样结果解耦，CPU 侧的预算计算、KV 块分配和 ZMQ/输入元数据构造可以与上一个 GPU step 完全并发，在高吞吐小模型或大卡 TP 场景下显著消弭 GPU 空档。
- **deliver 模式保住已付出算力**：常规抢占不轻易丢弃在途 GPU 刚算出来的 token，而是短暂挂起 1 个流水步等待其交付；若该 token 恰好触发 EOS，更直接省下整次昂贵的抢占重算。

**自测思考：**
1. 在 `AsyncScheduler._update_request_with_output()` 中，为什么必须用 `if not is_stale:` 护住 `request.num_output_placeholders -= len(new_token_ids)`？如果去掉这个判断会触发什么故障？
2. 为什么在 `WAITING` 接纳路径里，如果 `request.num_stale_output_tokens > 0 and not request.drop_stale_output` 必须跳过该请求，而 `drop_stale_output=True` 时却可以直接放行？
3. 在 `Scheduler.schedule()` L495 的提前停排公式 `num_computed_tokens + 2 - num_output_placeholders >= num_prompt_tokens + max_tokens` 里，为什么常数是 `+ 2`（即 `(num_computed_tokens + 1) - (num_output_placeholders - 1)`)？

> [!note]- 参考答案
>
> 1. **防止 `num_output_placeholders` 减成负数触发断言崩溃**：`_preempt_request()` 在抢占瞬间已经把 `request.num_output_placeholders` 清零了；当抢占前下发的在途批次随后返回结果时，`len(new_token_ids) > 0`，如果不加 `if not is_stale:` 保护，就会执行 `0 - len(new_token_ids) < 0`，直接触发 `assert request.num_output_placeholders >= 0` 崩溃。
>
> 2. **防止同一输出位置被重复采样和乱序交付**：`drop_stale_output=False` 意味着迟到结果返回时仍会被追加到 `_all_token_ids` 并吐给用户；如果不等它排空就把请求放回 `running` 重算，新批次会在旧结果落地前对同一个逻辑位置重新采样，导致结果重复或错位。相反，`drop_stale_output=True` 承诺迟到结果返回时直接整批丢弃，因此当前立刻恢复重算不会产生冲突。
>
> 3. **扣除未确定的草稿占位、只保留确定产出的 1 个保守 token**：在开启异步 + 投机采样时，`num_computed_tokens` 与 `num_output_placeholders` 都包含了尚未验证的草稿占位；最坏情况下所有草稿全被拒绝，本轮在途步也必然通过大模型主采样稳定产出至少 **1** 个有效 token（即去掉 `num_output_placeholders - 1` 个不确定的草稿占位），再叠加当前步的 `+ 1` 下界，合起来就是 `num_computed_tokens + 2 - num_output_placeholders`。只有连这个最坏下界都已触及 `num_prompt_tokens + max_tokens`，才能 100% 确定无需再排下一轮。

[章节目录](../README.md) · [上一篇：Batch Queue 与多批在途](01-Batch-Queue.md) · [下一篇：投机采样调度、CUDA Graph 对齐与动态 K](03-Speculative-Decoding-Scheduling.md)
