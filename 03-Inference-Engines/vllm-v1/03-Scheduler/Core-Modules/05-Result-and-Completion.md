---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 03-Scheduler
done: false
---

# 05 · 结果更新、判停与请求退场

## 1. 核心问题与设计动机

GPU 前向返回采样 token 后，调度器必须把结果精准回填到对应请求，并在同一时刻裁定请求是否应终止、归还 KV 块引用并通知 Worker 清理执行侧缓存。如果一轮返回多个 token 却未逐个判停，EOS 之后的垃圾 token 会污染输出与前缀哈希；如果每结束一条请求就立刻向 Worker 发起单独的同步清理 RPC，又会在高并发收尾时放大跨进程通信开销；而在异步 KV 传输或 PD 分离场景下，过早归还物理块更会导致正在发送的数据被覆盖。

本篇以同轮的 `SchedulerOutput` + `ModelRunnerOutput` 或外部取消指令为输入，覆盖结果追加、核心判停、队列退场与释放契约；文本停止字符串归 01，块池实际回收归 04，Worker 状态删除归 06。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `update_from_output`、`_update_request_with_output`、`finish_requests`、`_free_request`、`_free_blocks` | 结算在途数、追加输出、队列退场与延迟/即时释放调度 |
| [utils.py](../../../../repos/vllm/vllm/v1/core/sched/utils.py) | `check_stop` | 执行最短长度、EOS、停止 token、长度上限与重复检测 |
| [request.py](../../../../repos/vllm/vllm/v1/request.py) | `RequestStatus`、`_FINISHED_REASON_MAP` | 定义核心终态并映射为交付入口的 `FinishReason` |

| 核心终态 (`RequestStatus`) | 触发条件 | 交付原因 (`FinishReason`) |
| --- | --- | --- |
| `FINISHED_STOPPED` | 命中 `eos_token_id` 或 `stop_token_ids` | `STOP` |
| `FINISHED_LENGTH_CAPPED` | `num_tokens >= max_model_len` 或 `num_output_tokens >= max_tokens` | `LENGTH` |
| `FINISHED_ABORTED` | 外部取消（客户端断连或入口停止串反馈） | `ABORT` |
| `FINISHED_ERROR` / `FINISHED_REPETITION` | 语法/执行报错或命中重复检测 | `ERROR` / `REPETITION` |

## 3. 主干机制与关键代码

### 3.1 逐 token 追加并即时判停，一旦命中立刻截断本轮多余输出

`update_from_output()` 遍历 `scheduler_output.num_scheduled_tokens`，先扣减 `request.num_in_flight_tokens` 并跳过执行期间已被取消/结束的请求（L1733–L1755）。随后调用 `_update_request_with_output()`：**每追加一个 token 就调用一次 `check_stop()`**，只要命中任意终态立即 `del new_token_ids[num_new:]` 截断尾部冗余 token 并跳出循环，确保构造出的 `EngineCoreOutput` 干净无脏尾。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_update_request_with_output
# 源码范围：L2101–L2111（连续节选）
stopped = False
for num_new, output_token_id in enumerate(new_token_ids, 1):
    request.append_output_token_ids(output_token_id)

    # Check for stop and update request state.
    # This must be called before we make the EngineCoreOutput.
    stopped = check_stop(request, self.max_model_len)
    if stopped:
        del new_token_ids[num_new:]  # Trim new tokens if needed.
        break
return new_token_ids, stopped
```

`check_stop()` 先守住 `min_tokens` 下限（L100–L101），再按“EOS → 停止 token 集合 → 总长/输出上限 → 可选重复检测”的固定优先级裁定终态：

```python
# 文件：vllm/v1/core/sched/utils.py
# 类：无（模块级函数）
# 函数：check_stop
# 源码范围：L103–L117（连续节选）
last_token_id = request.output_token_ids[-1]
if last_token_id == sampling_params.eos_token_id:
    request.status = RequestStatus.FINISHED_STOPPED
    return True

if last_token_id in (sampling_params.stop_token_ids or ()):
    request.status = RequestStatus.FINISHED_STOPPED
    request.stop_reason = last_token_id
    return True
if (
    request.num_tokens >= max_model_len
    or request.num_output_tokens >= request.max_tokens
):
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    return True
```

### 3.2 正常结束与外部取消共用退场收口，经 finished_req_ids 与 delay_free_blocks 解耦清理

正常判停或外部 `finish_requests()`（对无效/已结束 ID 幂等跳过，并批量移出 `running`/`waiting`/`skipped_waiting`）最终都会合流到 `_free_request()`：先释放 encoder 缓存并将 `request_id` 写入 `self.finished_req_ids`；再结合 `connector_delay_free_blocks` 判断是否立刻调用 `_free_blocks()`（归还 KV 块引用并 `del self.requests[request_id]`），还是将物理块释放延后。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_free_request
# 源码范围：L2317–L2327（连续节选）
self.encoder_cache_manager.free(request)
request_id = request.request_id
self.finished_req_ids.add(request_id)
if self.finished_req_ids_dict is not None:
    self.finished_req_ids_dict[request.client_index].add(request_id)

delay_free_blocks |= connector_delay_free_blocks
if not delay_free_blocks:
    self._free_blocks(request)

return kv_xfer_params, ec_xfer_params
```

## 4. 容易误解的点

- **核心判停与入口判停分工明确**：`check_stop()` 只认整型 `eos_token_id`、`stop_token_ids` 与长度/重复规则；跨 token 的文本停止字符串由入口 `OutputProcessor` 解码后判定，再通过 `finish_requests(..., FINISHED_ABORTED)` 回传退场。
- **中间 Prefill 分块不交付输出**：当模型对未完成 Prefill 的请求返回空 `new_token_ids` 且未判停时，`should_emit_output` 为假，不会构造多余的空 `EngineCoreOutput`。
- **请求标记终态 ≠ 立即从 `self.requests` 删除**：当 `delay_free_blocks=True`（如远端异步 KV 传输未完成）时，请求对象暂留在 `self.requests` 中，因此 `update_from_output()` 必须同时用 `request is None or request.is_finished()`（L1747）判重，不能只判 `is None`。

## 5. 性能视角与自测

- **逐 token 判停并就地截断防止脏数据扩散**：在单步可能产生多 token 的路径（如推测解码）中，命中终止条件后立刻 `del new_token_ids[num_new:]` 并终止循环，既避免把越界 token 发给入口多做无谓反分词，也避免把无效 token 写入 `_all_token_ids` 污染前缀缓存哈希。
- **`finished_req_ids` 搭车下一轮 `SchedulerOutput` 批量清理 Worker 状态**：调度器不在请求结束瞬间单独向 Worker 发清理控制消息，而是攒在 `self.finished_req_ids` 集合里随下一次 `schedule()` 捎带给执行侧，把零散控制通信摊薄为零额外 RPC；同理 `finish_requests()` 也先收集待删集合再一次性从队列批量剔除（L2279–L2283），减少高并发断连下的多次 $O(N)$ 列表搬移。
- **`delay_free_blocks` 与 `defer_block_free` 为 PD 分离与多批在途护航**：Prefill/Decode 分离架构下，Prefill 节点算完首 token 请求即结束，但后台 KVConnector 仍在 RDMA/网络传输该请求的 KV 块；通过 `connector_delay_free_blocks` 延后归还物理块（以及多批在途下 `_free_request_blocks` 校验 `last_sched_seq <= processed_step_seq` 栅栏），在不阻塞调度主循环的前提下彻底消除了异步读写竞态。

**自测思考：**
1. 如果请求已全部结束、`self.running` 和 `self.waiting` 都为空，但 `self.finished_req_ids` 非空，为什么 `Scheduler.has_requests()` 仍需关注收尾，否则 Worker 侧会出现什么问题？
2. 为什么 `update_from_output()` 源码注释（L1728）特别强调 `for req_id, num_tokens_scheduled in num_scheduled_tokens.items():` 这层循环可能成为性能瓶颈？
3. 在 PD 分离（Prefill-Decode Disaggregation）架构中，如果去掉 `connector_delay_free_blocks` 而在 Prefill 结束瞬间直接调用 `_free_blocks()`，会发生什么数据一致性故障？

> [!note]- 参考答案
>
> 1. **Worker 侧缓存的请求状态会永久滞留泄漏**：执行侧（`GPUModelRunner`）在本地持久化缓存了活跃请求的 `InputBatch` 状态，依靠下一次 `SchedulerOutput.finished_req_ids` 才知道释放它们。如果因为没有未完成请求就直接停步、不再把残留的 `finished_req_ids` 送下去，Worker 里的旧请求槽位将一直得不到清理，甚至占满 `max_num_reqs` 槽位。
>
> 2. **高并发单步迭代次数大且位于核心同步热路径**：现代大卡高并发下，单步 `len(num_scheduled_tokens)` 可达上千条请求，且该循环处于每轮 Decode 必经的 CPU 主线程关键路径上；循环内任何多余的对象深拷贝、字典重建或同步 I/O 都会被放大千倍，直接推高每步 CPU 调度气泡（Bubble）并拉低 GPU 利用率。
>
> 3. **RDMA 传输中的 KV 块被新请求覆写导致 Decode 乱码**：Prefill 节点算完首 token 后即判停退场，但后台 KVConnector 往往正在异步把该请求的 KV 显存通过 RDMA 发送给 Decode 节点；若此时立刻调用 `_free_blocks()` 把物理块还回空闲池，下一轮新请求借走并覆写这些物理槽，就会让 Decode 节点收到半新半旧的损坏 KV 数据。

[章节目录](../README.md) · [上一篇：KV 接口约束、抢占选择与恢复](04-KV-Constraints-and-Preemption.md)
