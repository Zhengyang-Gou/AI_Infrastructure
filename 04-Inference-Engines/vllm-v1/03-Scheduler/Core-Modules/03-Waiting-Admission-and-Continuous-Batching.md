---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 03-Scheduler
done: true
---

# 03 · WAITING 接纳与连续批处理

## 1. 核心问题与设计动机

静态批处理必须等整批中最慢的请求彻底结束才能接纳新请求，造成严重的 GPU 尾部空转；而 Continuous Batching 要求每轮只要存在剩余 `token_budget` 和 `max_num_seqs` 空位，就能把等待中的新请求或被抢占请求动态合批。与此同时，等待队列里可能混杂语法尚未编译完、远端 KV 尚在拉取或受 `max_loras` 限制的受阻请求——不能让它们堵死队头；且已入队的长 Prompt 不能在每步 Decode 时向 Worker 重复序列化发送。

本篇承接 RUNNING 调度后的剩余预算，覆盖 `waiting`/`skipped_waiting` 协调接纳、策略队列与 `SchedulerOutput` 增量打包；前缀匹配与块分配细节归 04，Worker 消费归 06。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `schedule`（WAITING 路线）、`_select_waiting_queue_for_scheduling`、`_make_cached_request_data` | 双队列选取、前缀接入、准入裁剪与增量计划打包 |
| [request_queue.py](../../../../repos/vllm/vllm/v1/core/sched/request_queue.py) | `FCFSRequestQueue`、`PriorityRequestQueue` | 抽象 FIFO 双端队列与最小堆优先级队列 |
| [output.py](../../../../repos/vllm/vllm/v1/core/sched/output.py) | `NewRequestData`、`CachedRequestData`、`SchedulerOutput` | 首次全量建档与后续增量更新的交接契约 |

| 对比维度        | 左侧实现                                             | 右侧实现                                                                            |
| ----------- | ------------------------------------------------ | ------------------------------------------------------------------------------- |
| 等待双队列       | `waiting`：新到普通请求与被抢占恢复请求                         | `skipped_waiting`：因语法/远端 KV/LoRA 等暂被跳过的请求                                       |
| 调度策略队列      | `FCFSRequestQueue`（`deque`）：按到达序，支持队首插回          | `PriorityRequestQueue`（`heapq`）：按 `(priority, arrival_time, request_id, id)` 升序 |
| Worker 交接载荷 | `scheduled_new_reqs`（`NewRequestData`）：首次全量输入与参数 | `scheduled_cached_reqs`（`CachedRequestData`）：仅传增量块与进度                           |

## 3. 主干机制与关键代码

### 3.1 用 waiting 与 skipped_waiting 双队列防队头阻塞，按策略统一选择队首

仅当本轮未发生抢占（`not preempted_reqs`）且引擎处于 `PauseState.UNPAUSED` 时，才进入 WAITING 循环，并受 `len(self.running) + num_waiting_for_streaming_input < max_num_running_reqs` 与 `token_budget > 0` 双重门控。每轮先由 `_select_waiting_queue_for_scheduling()` 选队列：FCFS 优先重检历史跳过的 `skipped_waiting` 防饥饿；Priority 则直接比较两队队首的 `Request.__lt__`。若队首依赖未就绪或超出 `max_loras`，便用 `step_skipped_waiting.prepend_request(request)` 暂存，循环结束后再执行 `self.skipped_waiting.prepend_requests(step_skipped_waiting)`（L1100–L1101）——在 FCFS 双端队列中，`prepend_request`（`appendleft`）先逆序入局部队，`prepend_requests`（`extendleft`）再次逆序回插队首，**两次反转恰好保持被跳过请求的原始先后顺序**。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_select_waiting_queue_for_scheduling
# 源码范围：L2064–L2074（连续节选）
def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
    if self.policy == SchedulingPolicy.FCFS:
        return self.skipped_waiting or self.waiting or None

    # PRIORITY mode: compare queue heads when both queues are non-empty.
    if self.waiting and self.skipped_waiting:
        waiting_req = self.waiting.peek_request()
        skipped_req = self.skipped_waiting.peek_request()
        return self.waiting if waiting_req < skipped_req else self.skipped_waiting

    return self.waiting or self.skipped_waiting or None
```

### 3.2 前缀命中折算为初始进度，enable_chunked_prefill 决定预算不足时切片还是停步

对 `num_computed_tokens == 0` 的请求，先调用 `kv_cache_manager.get_computed_blocks(request)` 取得本地命中长度作为起始进度，待算量统一取 `request.num_tokens - num_computed_tokens`（使用 `num_tokens` 而非 `num_prompt_tokens` 以兼容带已生成 token 的被抢占恢复请求）。经 `long_prefill_token_threshold` 截断后，若关闭 `enable_chunked_prefill` 且需求仍超剩余预算，立刻 `break` 终止本轮接纳；开启时则取 `min(num_new_tokens, token_budget)` 切块，KV 分配成功后移入 `self.running` 并按原状态归入 `scheduled_new_reqs` 或 `scheduled_resumed_reqs`。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L899–L913（连续节选）
threshold = self.scheduler_config.long_prefill_token_threshold
if 0 < threshold < num_new_tokens:
    num_new_tokens = threshold

# chunked prefill has to be enabled explicitly to allow
# pooling requests to be chunked
if (
    not self.scheduler_config.enable_chunked_prefill
    and num_new_tokens > token_budget
):
    # If chunked_prefill is disabled,
    # we can stop the scheduling here.
    break

num_new_tokens = min(num_new_tokens, token_budget)
```

### 3.3 首次全量建档、后续增量 diff，将每轮跨进程载荷压到最低

`schedule()` 末尾将 `scheduled_new_reqs` 包装为 `NewRequestData`（含完整 `prompt_token_ids`、`sampling_params` 与块 ID 列表），供 Worker 首次建立持久请求状态；而 `scheduled_running_reqs` 与 V1 Model Runner（`use_v2_model_runner=False`）下的 `scheduled_resumed_reqs` 统一交给 `_make_cached_request_data()` 构造紧凑的 `CachedRequestData`——常规单卡/TP 路径下既不重传 Prompt 也不重传采样 token（Worker 本地已缓存），仅增量同步新分配块 ID 与进度。注意 L91–L93（源码 L1448–L1450）的保护分支：在 MRV1 下，若请求不在 `self.prev_step_scheduled_req_ids` 中（例如被抢占恢复或隔轮未入选），Worker 本地缓冲可能已不完整或缺少最新输出，因此会补传完整 `all_token_ids`；而启用 `use_v2_model_runner=True` 时，调度器会在打包前直接把 `scheduled_resumed_reqs` 合并进 `scheduled_new_reqs`（`scheduler.py` L1132–L1142），以全量 `NewRequestData` 重建恢复请求，不再维护 `prev_step_scheduled_req_ids`。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_make_cached_request_data
# 源码范围：L1446–L1457（连续节选）
if idx >= num_running_reqs:
    resumed_req_ids.add(req_id)
if not self.use_v2_model_runner:  # noqa: SIM102
    if req_id not in self.prev_step_scheduled_req_ids:
        all_token_ids[req_id] = req.all_token_ids.copy()
new_block_ids.append(
    req_to_new_blocks[req_id].get_block_ids(allow_none=True)
)
num_computed_tokens.append(req.num_computed_tokens)
num_output_tokens.append(
    req.num_output_tokens + req.num_output_placeholders
)
```

## 4. 容易误解的点

- **`scheduled_cached_reqs` 不代表命中了 Prefix Cache**：这里的 “cached” 指 Worker 进程已缓存该请求的元信息；即使关闭前缀缓存，所有已在 `running` 中的请求自第二轮起均走 `CachedRequestData`。
- **`resumed_req_ids` 中的 `new_block_ids` 是全量替换而非追加**：被抢占时原 KV 块已释放，恢复接纳时新块表会直接覆盖 Worker 旧块表。
- **`PriorityRequestQueue.prepend_request()` 并非插到队首**：最小堆不存在“队首插回”语义，它内部直接执行 `heappush`（`request_queue.py` L160–L165），顺序始终严格由 `(priority, arrival_time, request_id, id)` 决定；且新到的高优先级请求不会立刻打断正在运行的低优先级请求，只能在等待队首优先接纳或在 KV 不足时决定抢占对象。
- **跳过受阻请求与预算不足停步是两种控制流**：语法/远端 KV/LoRA 受阻会 `continue` 放进 `skipped_waiting` 让后面请求先走；而关闭 Chunked Prefill 遇预算不足或 `allocate_slots` 返回 `None` 则是直接 `break` 结束本轮接纳。

## 5. 性能视角与自测

- **为什么必须严格“先 RUNNING、后 WAITING”**：已在 `running` 中的请求正占用着大量 KV 显存，优先把每轮预算分给它们能尽快推动其完成并整批释放显存；反之若先放新请求进场，会导致大批半成品请求同时盘踞显存，迅速触发抢占雪崩与显存抖动。
- **`NewRequestData` vs `CachedRequestData` 协议削减跨进程通信与 CPU 重建开销**：对于 32K–128K 长上下文请求，如果每步 Decode 都把 `prompt_token_ids` 和 `SamplingParams` 重新发给 Worker，ZMQ/RPC 序列化与执行侧状态重建会成为显著 CPU 瓶颈；增量协议把常态每步通信量从 $O(L_{\text{prompt}})$ 降至 $O(1)$。
- **FCFS（`deque`）与 Priority（最小堆）的算法复杂度与公平性权衡**：`FCFSRequestQueue` 的入队、出队、队首插回均为 $O(1)$，绝对无饥饿；`PriorityRequestQueue` 的入队/出队为 $O(\log N)$、批量移除退场请求需 $O(N)$ `heapify`，能在 SLA 分级场景显著压低 VIP 请求排队延迟，但高优流量持续饱和时会令低优请求产生长尾饥饿，需由上层配合优先级老化或超时保护。

**自测思考：**
1. 为什么在 `CachedRequestData` 中，单卡/TP 模式下 `new_token_ids` 可以为空，而开启流水线并行（PP 且非异步）时却必须由调度器把刚采样的 token 发回 Worker？
2. 为什么关闭 `enable_chunked_prefill` 时，遇到队首大请求超出剩余 `token_budget` 选择直接 `break` 而不是跳过它去接纳后面更短的请求？
3. 在什么场景下 `skipped_waiting` 的存在能显著提高系统有效吞吐？

> [!note]- 参考答案
>
> 1. **采样结果所在 Worker 与首阶段输入 Worker 是否为同一进程**：单卡或纯 TP 模式下，每个 Worker 都能拿到本轮刚采样出的 token 并直接缓存在本地 `InputBatch` 里，下一轮无需调度器再传回；而在非异步 PP 模式下，采样只发生在最后一个 PP stage，首阶段（stage 0）的 Worker 与末阶段之间没有直接回传通道，因此必须由调度器通过 `new_token_ids` 把上轮采样 token 发给 stage 0。
>
> 2. **防止大请求在持续短请求洪峰下被永久饿死**：关闭 Chunked Prefill 后，长 Prompt 必须整段一次装进 `token_budget`。如果每次剩余预算不够就跳过它去放后面的短请求，只要短请求源源不断把每轮预算消耗掉一部分，队首的大请求就会永远等不到完整预算，造成严重的饥饿与长尾 TTFT。
>
> 3. **混合阻塞型请求与普通请求共存时**：例如部分请求正在后台异步编译复杂 JSON Schema 语法、拉取远端 PD 分离的 KV、或等待稀缺的 LoRA 槽位；将它们暂移到 `skipped_waiting` 后，后续已就绪的普通请求可以立刻越过队头阻塞上 GPU 执行，避免整个等待队列空等。

[章节目录](../README.md) · [上一篇：Token 进度与 RUNNING 请求预算](02-Token-Budget-and-Running-Schedule.md) · [下一篇：KV 接口约束、抢占选择与恢复](04-KV-Constraints-and-Preemption.md)
