---
module: 05-Distributed-and-PD-Serving
submodule: 04-pd-disaggregation-and-serving
topic: 04-pd-disaggregation-and-serving
done: true
---

# 01 · KVConnector 与 PD 分离调度器状态机

## 1. 核心问题与设计动机

在单机推理中，KV Cache 只需在本地 GPU 显存块池内查询与复用；但在 **PD 分离（Prefill-Decode Disaggregation）** 或 **外置 KV 存储（Offloading / LMCache / Mooncake）** 架构下，Prefill 节点（Producer）算完 Prompt 的 KV 后必须跨节点/跨层级传给 Decode 节点（Consumer）。这给 [03 · Scheduler](../../04-Inference-Engines/vllm-v1/03-Scheduler/README.md) 引入了四个单机主线完全不存在的工程难题：

1. **本地与远端前缀重叠裁决**：本地 Prefix Cache 可能命中到半块（sub-block tail），远端又可能有更长的命中，直接叠加会触发 Copy-on-Write 竞态。
2. **异步拉取期间的显存死锁**：Decode 节点拉取远端 KV 需提前分配目标 GPU 块，但请求在拉取完成前无法推进前向计算、也不能像 `RUNNING` 请求那样被简单抢占；若无节制放行异步拉取，会把所有空闲块锁死，导致已在跑的 Chunked Prefill 卡死。
3. **传输失败与异步释放竞态**：网络/远端缓存可能丢块（invalid blocks）；Prefill 节点算完首 token 就退场但 RDMA 仍在后台发送；多批在途（`max_concurrent_batches > 1`）下，前一批 GPU 写入还没结束，Consumer 端的新异步拉取就可能覆写刚归还的块。

vLLM V1 通过 `KVConnectorBase_V1` 把上述外部存储/传输协议解耦出调度主循环，并在 `Scheduler` 内围绕 `WAITING_FOR_REMOTE_KVS`、`failed_recving_kv_req_ids`、`_inflight_prefills` 与 `defer_block_free` 构造了一套完整状态机。本篇聚焦 **Scheduler 侧状态机与契约**；基础单机调度主线见 [03 · Scheduler](../../04-Inference-Engines/vllm-v1/03-Scheduler/README.md)，多批在途基础见 [07 · Runtime Optimizations](../../04-Inference-Engines/vllm-v1/07-Runtime-Optimizations/README.md)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `schedule`（L745–L1053）、`_build_kv_connector_meta` | 查本地/远端命中、异步拉取占块入挂起态、打包 `kv_connector_metadata` |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `_update_from_kv_xfer_finished`、`_try_promote_blocked_waiting_request`、`_update_waiting_for_remote_kv` | 接收 Worker 传输完成信号、升迁阻塞请求、提交前缀缓存与全命中退 1 |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `_handle_invalid_blocks`、`_update_requests_with_invalid_blocks` | 远端 KV 加载失败时的截断重算或报错退场 |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `_inflight_prefill_reserved_blocks`、`_free_request_blocks`、`_drain_deferred_frees` | 异步拉取防死锁预留、多批在途延迟释放栅栏 |

| 关键状态 / 集合 | 含义与作用 |
| --- | --- |
| `RequestStatus.WAITING_FOR_REMOTE_KVS` | 已分配目标 GPU 块并下发异步 KV 拉取，暂挂于 `skipped_waiting` 等待传输完成 |
| `finished_recving_kv_req_ids` | Worker 通过 `KVConnectorOutput.finished_recving` 上报的拉取完成请求集合 |
| `failed_recving_kv_req_ids` | 异步拉取发生坏块且策略为 `recompute` 时标记的待重试集合 |
| `_inflight_prefills` | 尚未完成 Prefill（含分块中与异步拉取中）的请求集合，用于计算未分配的剩余块预留 |
| `defer_block_free` / `deferred_frees` | 多批在途 + Consumer 模式下启用，按 `sched_step_seq` / `processed_step_seq` 栅栏延迟归还物理块 |

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request()
    WAITING --> WAITING_FOR_REMOTE_KVS: load_kv_async=True\n占块(含防死锁预留)\n挂入 skipped_waiting
    WAITING --> RUNNING: 同步命中或无远端命中\nallocate_slots 成功
    WAITING_FOR_REMOTE_KVS --> WAITING: finished_recving 到达\n_try_promote 升迁\n(全命中则 computed=num_tokens-1)
    WAITING_FOR_REMOTE_KVS --> WAITING: invalid_block_ids + recompute\n截断回退有效前缀或释放重试
    WAITING_FOR_REMOTE_KVS --> FINISHED_ERROR: invalid_block_ids + fail
    RUNNING --> FINISHED_STOPPED: Prefill 节点产首 token 退场
    FINISHED_STOPPED --> 延迟持块: connector_delay_free_blocks=True\n保留在 self.requests
    延迟持块 --> 已彻底释放: finished_sending 到达\n_free_blocks()
```

## 3. 主干机制与关键代码

### 3.1 本地 vs 远端前缀命中裁决：用块对齐边界消除 sub-block 冲突

当 `request.num_computed_tokens == 0` 且配置了 `self.connector` 时，调度器先调用 `get_computed_blocks_for_connector()` 查本地前缀，再把**向下块对齐**的 `block_aligned_local` 交给 `connector.get_num_new_matched_tokens()` 查远端命中：

- 若远端返回 `ext_tokens is None`（元数据查询暂未就绪），直接跳过并暂存至 `step_skipped_waiting`。
- 若本地命中存在非对齐尾块（`partial_tail > 0`）：只有当远端新增命中 `ext_tokens > partial_tail`（严格超过本地总命中）时，才裁剪掉本地尾块改由远端整块加载；否则保留本地尾块、放弃远端加载并将 `load_kv_async = False`，彻底避免远端异步写入与本地部分块 Copy-on-Write 产生竞态。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L769–L811（连续节选）
if self.connector is not None:
    # Present a block-aligned local hit to the connector so
    # a strictly longer remote hit can supersede a local
    # sub-block tail without racing its copy-on-write.
    partial_tail = num_new_local_computed_tokens % self.block_size
    block_aligned_local = (
        num_new_local_computed_tokens - partial_tail
    )
    ext_tokens, load_kv_async = (
        self.connector.get_num_new_matched_tokens(
            request, block_aligned_local
        )
    )

    if ext_tokens is None:
        # The request cannot be scheduled because
        # the KVConnector couldn't determine
        # the number of matched tokens.
        request_queue.pop_request()
        step_skipped_waiting.prepend_request(request)
        continue

    if partial_tail and ext_tokens > partial_tail:
        # Remote strictly exceeds the full local hit: drop the
        # sub-block tail so no CoW is needed, and let the load
        # cover it. Trim the partial block out of the local
        # computed blocks so it is not adopted from the cache.
        new_computed_blocks = (
            self.kv_cache_manager.truncate_computed_blocks(
                new_computed_blocks, block_aligned_local
            )
        )
        num_new_local_computed_tokens = block_aligned_local
        num_external_computed_tokens = ext_tokens
    elif partial_tail:
        # Remote does not exceed the full local hit: keep the
        # local sub-block tail and load nothing external.
        num_external_computed_tokens = 0
        # Nothing to load remotely -> not an async-load step;
        # clearing avoids the `load_kv_async` assert below.
        load_kv_async = False
    else:
        num_external_computed_tokens = ext_tokens
```

### 3.2 异步拉取 `load_kv_async`：只占块不算前向，并用 `_inflight_prefills` 防死锁

当 `load_kv_async=True` 时，本轮不给该请求安排任何本地计算（`num_new_tokens = 0`），也不预留投机 lookahead 槽位（避免本地与远端块数错配），并把 `delay_cache_blocks=True` 传入 `allocate_slots()`——**数据尚未落地前绝不能把这些块注册进 Prefix Cache**。

最关键的是 `reserved_blocks = self._inflight_prefill_reserved_blocks()`：因为异步拉取中的请求不进 `self.running`、本轮无法被抢占，如果空闲块被大量异步拉取瓜分光，正在分块 Prefill 的在途请求后续将无块可分。因此准入异步拉取前，必须先把所有 `_inflight_prefills` 未来跑完各自整段序列仍需的块数从可用池中扣除。

分配成功后，请求状态切为 `WAITING_FOR_REMOTE_KVS`、记录预期 `num_computed_tokens`、加入 `_inflight_prefills` 与 `step_skipped_waiting`，并经 `connector.build_connector_meta(scheduler_output)` 把拉取计划随本轮 `SchedulerOutput` 下发给 Worker。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L965–L985（连续节选）
reserved_blocks = 0
if load_kv_async:
    # An async load holds its blocks for the whole transfer with
    # no forward progress and isn't preemptible here. Admit it
    # only if it fits in (free - other in-flight reservations), to
    # avoid deadlock and predictable preemptions.
    reserved_blocks = self._inflight_prefill_reserved_blocks()

new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_new_computed_tokens=num_new_local_computed_tokens,
    new_computed_blocks=new_computed_blocks,
    num_lookahead_tokens=effective_lookahead_tokens,
    num_external_computed_tokens=num_external_computed_tokens,
    delay_cache_blocks=load_kv_async,
    num_encoder_tokens=num_encoder_tokens,
    full_sequence_must_fit=self.scheduler_reserve_full_isl,
    reserved_blocks=reserved_blocks,
    has_scheduled_reqs=bool(self.running),
)
```

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L1023–L1042（连续节选）
if load_kv_async:
    # If loading async, allocate memory and put request
    # into the WAITING_FOR_REMOTE_KV state.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    step_skipped_waiting.prepend_request(request)
    # Set num_computed_tokens even though KVs are not yet loaded.
    # request.num_computed_tokens will not be used anywhere until
    # the request finished the KV transfer.
    #
    # If a transfer error is reported by the connector,
    # request.num_computed_tokens will be re-set accordingly in
    # _update_requests_with_invalid_blocks.
    #
    # When the transfer is finished, either successfully or not,
    # request.num_computed_tokens will correctly reflect the number
    # of computed tokens.
    # _update_waiting_for_remote_kv will then cache
    # only the successfully loaded tokens.
    request.num_computed_tokens = num_computed_tokens
    self._inflight_prefills.add(request)
```

### 3.3 传输完成回调、升迁与全命中退 1 token

每轮 `update_from_output()` 末尾调用 `_update_from_kv_xfer_finished(kv_connector_output)` 处理两端异步完成通知：
- **Decode 侧（`finished_recving`）**：若请求仍在 `WAITING_FOR_REMOTE_KVS`，登记到 `finished_recving_kv_req_ids`；若传输期间已被外部取消（`is_finished()`），此时才安全调用 `_free_blocks()`。
- **Prefill 侧（`finished_sending`）**：Prefill 节点在 `_free_request()` 时因 `connector_delay_free_blocks=True` 暂时保留了 `self.requests[req_id]` 与物理块，直到收到 `finished_sending` 才真正释放。同时 `Scheduler.has_requests()` 与 `has_finished_requests()` 专门检查“滞留在 `self.requests` 中待延迟释放的请求”以及 `connector.has_pending_push_work()`（L2394–L2421），防止引擎在全部活跃请求跑完但 RDMA 还没发完时提前静默休眠。

下一轮 `schedule()` 扫到 `skipped_waiting` 中的该请求时，`_try_promote_blocked_waiting_request()` 调用 `_update_waiting_for_remote_kv()` 把已落地的块真正写入 Prefix Cache，并将状态升迁回 `WAITING`（若此前被抢占过则回 `PREEMPTED`）。**特别注意**：若远端命中覆盖了整条 Prompt（`num_computed_tokens == request.num_tokens`），必须主动回退 1 个 token（`request.num_tokens - 1`），迫使 Decode 节点重算最后一个位置以产出 logits 并采样下一个 token。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_update_waiting_for_remote_kv
# 源码范围：L2666–L2676（连续节选）
else:
    # Now that the blocks are ready, actually cache them.
    # This will cache the blocks iff caching is enabled.
    self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

    # on a full prompt hit, we need to re-compute the last token
    # in order to be able to sample the next token
    if request.num_computed_tokens == request.num_tokens:
        request.num_computed_tokens = request.num_tokens - 1

self.finished_recving_kv_req_ids.remove(request.request_id)
```

### 3.4 KV 加载失败容错：按块截断重算（`recompute`）vs 直接报错（`fail`）

当远端存储节点抖动、缓存被驱逐或网络传输失败时，Worker 侧 `KVConnector` 通过 `kv_connector_output.invalid_block_ids` 上报受损的物理块 ID。`update_from_output()` 在主结果循环之前先调用 `_handle_invalid_blocks()`：

1. 分别扫描异步拉取队列（`skipped_waiting` 中 `WAITING_FOR_REMOTE_KVS`，尚未入缓存故 `evict_blocks=False`）和同步加载的 `self.running`（已入缓存故 `evict_blocks=True`）。
2. `_update_requests_with_invalid_blocks()` 沿每条请求的块表找到**第一个受损块下标 `idx`**，将 `request.num_computed_tokens` 截断回 `idx * self.block_size`（保留最长有效前缀）。若多条请求共享同一受损块（同步路径），仅首条请求负责将其标记重算，其余请求回退到 `req_num_computed_tokens` 等待复用。
3. 按 `kv_load_failure_policy` 分流：
   - **`recompute`（默认）**：异步失败请求记入 `failed_recving_kv_req_ids`（待 `finished_recving` 到达后在 `_update_waiting_for_remote_kv` 中只缓存有效前缀，或有效前缀为 0 时释放整批块重查本地缓存）；同步失败请求本轮在 `update_from_output` 跳过输出交付，下轮按截断后的进度自动重算。
   - **`fail`**：从块池驱逐受损块及下游依赖块，并将全部受影响请求交给 `finish_requests(..., FINISHED_ERROR)` 向客户端返回错误。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_handle_invalid_blocks
# 源码范围：L2894–L2915（连续节选）
if should_fail:
    all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
    logger.error(
        "Failing %d request(s) due to KV load failure "
        "(failure_policy=fail, %d tokens affected). Request IDs: %s",
        total_failed_requests,
        total_failed_tokens,
        all_failed_req_ids,
    )
    return all_failed_req_ids

logger.warning(
    "Recovered from KV load failure: "
    "%d request(s) rescheduled (%d tokens affected).",
    total_failed_requests,
    total_failed_tokens,
)

# Mark async requests with KV load failures for retry once loading completes
self.failed_recving_kv_req_ids |= async_failed_req_ids
# Return sync affected IDs to skip in update_from_output
return sync_failed_req_ids
```

### 3.5 多批在途下的 `defer_block_free` 栅栏与 CoW 延迟释放

当 **多批在途（`max_concurrent_batches > 1`，如 Async Scheduling 或 PP）** 与 **Consumer 侧 `KVConnector`** 同时开启时，会出现跨流写后写竞态：
- 第 $t$ 步的 GPU 前向仍在往请求 $R$ 的物理块写 KV；
- 调度器在第 $t+1$ 步前就因为取消/抢占释放了 $R$ 的块；
- 紧接着第 $t+1$ 步的新请求通过异步 KVConnector（在独立 CUDA/RDMA 流上，不与第 $t$ 步前向流保序）重新申请到了同一批物理块并开始写入远端 KV——结果被尚未落盘的第 $t$ 步 GPU 写入静默破坏。

为此 `Scheduler.__init__` 自动开启 `self.defer_block_free = True`（L154–L156），用单调递增的非空步序号 `sched_step_seq` 与结算序号 `processed_step_seq` 建一道软件栅栏：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_free_request_blocks
# 源码范围：L2341–L2354（连续节选）
def _free_request_blocks(self, request: Request):
    """Free the request's KV blocks, deferring the return to the block
    pool when an in-flight GPU step may still write them.
    """
    if not self.defer_block_free or (
        # Last scheduled step already processed: no in-flight write remains
        # (always the case for a normal finish), so free now.
        request.last_sched_seq <= self.processed_step_seq
    ):
        self.kv_cache_manager.free(request)
        return
    blocks = self.kv_cache_manager.pop_blocks_for_free(request)
    if blocks:
        self.deferred_frees.append((self.sched_step_seq, blocks))
```

每次非空步在 `update_from_output()` 结算时递增 `self.processed_step_seq` 并调用 `_drain_deferred_frees()`（L1686–L1688、L2367–L2380），只有当 `fence <= processed_step_seq` 时才将块按逆序归还 `block_pool`（尾块先淘汰）。同样机制也保护 CoW 块拷贝源块（`_free_cow_retained_blocks`，L1181–L1190、L2356–L2365）。

## 4. 容易误解的点

- **`WAITING_FOR_REMOTE_KVS` 期间 `request.num_computed_tokens` 已被提前设为总命中数，但块还没进 Prefix Cache**：在 `schedule()` L1041 提前赋值仅用于记录预期加载终点，期间请求处于阻塞态不会被前向使用；真正入缓存要等到 `_update_waiting_for_remote_kv()` 调用 `cache_blocks()`（L2669），所以外部请求不会误命中正在半路传输的脏块。
- **异步拉取中取消请求不会立刻释块**：`finish_requests()` 检测到请求处于 `WAITING_FOR_REMOTE_KVS` 且尚未出现在 `finished_recving_kv_req_ids` 时（L2288–L2291），强制传 `delay_free_blocks=True`，必须等 Worker 上报 `finished_recving` 后才在 `_update_from_kv_xfer_finished()`（L2737）释块，防止 RDMA 写到已归还给别人的物理页（Use-After-Free）。
- **为什么 `requires_kv_delivery` 开启时抢占必须 `drop_stale_output=True`**：见 `_preempt_request()`（L620、L1284–L1285），某些连接器依赖完整 KV 交付契约，抢占释放块后在途前向的 KV 已失效，必须丢弃在途输出而非照常交付。

## 5. 性能视角与自测

- **以少量预留显存换取 PD 分离高并发下的零死锁**：`_inflight_prefill_reserved_blocks()` 让异步 KV 拉取严格让路于已在途的 Chunked Prefill 剩余块需求，把显存不足挡在拉取之前，避免昂贵的跨节点 RDMA 带宽白白消耗在随后必然触发抢占的请求上。
- **`recompute` 策略实现无感容错**：在大规模远端 KV 缓存池（如 Mooncake / LMCache）中，缓存淘汰与瞬时网络抖动是常态；按块粒度的最长有效前缀截断让单块丢失只重算后缀而非整段 Prompt 重来，兼顾可用性与吞吐。

**自测思考：**
1. 当 Decode 节点通过异步 `KVConnector` 拉取到 100% 完整 Prompt 的 KV（`num_computed_tokens == request.num_tokens`）时，为什么 `_update_waiting_for_remote_kv()` 还要把 `num_computed_tokens` 减 1？
2. 为什么只有在“多批在途（`max_concurrent_batches > 1`）**且**角色为 KV Consumer”时才需要启用 `defer_block_free` 栅栏？单批同步或纯 Producer 节点为什么不需要？
3. 如果去掉异步拉取时的 `reserved_blocks = self._inflight_prefill_reserved_blocks()`，在混合“大块 Chunked Prefill + 异步远端拉取”的场景下会发生什么？

> [!note]- 参考答案
>
> 1. **Decode 节点拉取的是 KV Cache，不包含采样出第 1 个新 token 所需的 logits**：KV Cache 只保存每层的 Key/Value，不保存最后一步的隐藏状态/logits。把 `num_computed_tokens` 退回 `num_tokens - 1` 后，该请求只需以 `num_new_tokens = 1` 跑一次极轻量前向（复用前 `N-1` 个已拉取的 KV，只算最后一个 token），即可产出 logits 并采样出第 1 个输出 token。
>
> 2. **存在跨流乱序覆写的前提是“旧前向还在写 + 新异步加载不排在旧前向之后”**：单批同步下，前一批 GPU 计算已完全同步结束才释放块，不存在残留写入；纯 Producer 节点只往外读 KV 不做异步拉取覆写；只有多批在途且为 Consumer 时，第 $t$ 步 GPU 写入尚未结束、第 $t+1$ 步的异步 KVConnector 加载就可能在独立流上先借走并写入同一物理块，因此需要 `processed_step_seq` 栅栏保序。
>
> 3. **未完成的 Chunked Prefill 陷入无块可分或反复抢占抖动**：处于 `WAITING_FOR_REMOTE_KVS` 的请求不在 `self.running` 中、无法被抢占循环回收；如果大量异步拉取把剩余空闲块全部锁死，正在分块推进的 `RUNNING` Prefill 请求在下一块分配失败时只能不断抢占其他 `RUNNING` 请求甚至连自己都被迫抢占，系统进入严重抖动乃至活锁。

[返回本节目录](README.md) · [下一篇：DP Prefill Balancing](02-DP-Prefill-Balancing.md) · [关联：03 · Scheduler](../../04-Inference-Engines/vllm-v1/03-Scheduler/README.md)
