---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 03-Scheduler
done: true
---

# 04 · KV 接口约束、抢占选择与恢复

## 1. 核心问题与设计动机

自回归生成的输出长度在接纳前不可预知：即便每轮 `token_budget` 与 `max_num_seqs` 都留有余量，随着在途请求不断追加输出 token，KV 块池仍可能突然告急。如果调度器直接报错会破坏服务可用性，如果随意放行新请求又会让系统陷入反复踢人、刚释放就塞满的活锁。

vLLM V1 围绕 `KVCacheManager.allocate_slots()` 构建了一套不对称的失败处理机制——RUNNING 路径通过重算抢占腾出空间，WAITING 路径立刻停步并借助 `scheduler_reserve_full_isl` 与 `watermark` 提前筑牢接纳防线。本篇止于调度侧的抢占选择、状态重置与恢复接纳契约；块池引用计数与前缀复用内部实现归 04。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `schedule`（抢占循环与 WAITING 分配）、`_preempt_request` | 分配失败响应、受害者选择、状态重置与回队 |
| [kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/kv_cache_manager.py) | `KVCacheManager.allocate_slots`、`free` | 调度依赖的 KV 分配与块引用交还接口契约 |
| [scheduler.py (config)](../../../../repos/vllm/vllm/config/scheduler.py) | `SchedulerConfig` | `scheduler_reserve_full_isl` 与 `watermark` 接纳门槛配置 |

| 关键配置 / 状态 | 含义与作用 |
| --- | --- |
| `preempted_reqs` | 本轮被抢占请求列表；非空时直接跳过本轮 WAITING 接纳 |
| `RequestStatus.PREEMPTED` | 已释放 KV 并退回等待队列，但保留全部 token 历史的未完成态 |
| `reset_preempted_req_ids` | 本轮抢占 ID 集合，随 `SchedulerOutput` 通知支持路径重置状态 |
| `scheduler_reserve_full_isl` | 默认 `True`；接纳前校验当前已知整段序列能否装进 KV 缓存 |
| `watermark` | 默认 `0.0`；有运行请求时，接纳新请求需额外保留的空闲块比例 |

## 3. 主干机制与关键代码

### 3.1 RUNNING 分配失败会循环抢占受害者并重试，WAITING 失败则直接停止本轮接纳

RUNNING 路径调用 `allocate_slots()` 返回 `None` 时进入 `while True` 抢占循环：FCFS 直接 `self.running.pop()` 弹出队尾（最晚接纳者）；Priority 则用 `max(self.running, key=lambda r: (r.priority, r.arrival_time))` 选出最低优先级（同级最晚到达）的请求。**关键差异在于**：Priority 选中的受害者可能在本轮稍早已被排入 `scheduled_running_reqs`，因此必须撤回其已扣减的 `token_budget`、`req_to_new_blocks`、推测/encoder 预算并把 `req_index -= 1`（L596–L613）。若被迫抢占到当前 `request` 自身，则退出循环。相反，WAITING 路径 `allocate_slots()` 失败时只需释放 encoder 缓存并 `break`，不影响已排好的 RUNNING 批次。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L590–L601（连续节选）
if self.policy == SchedulingPolicy.PRIORITY:
    preempted_req = max(
        self.running,
        key=lambda r: (r.priority, r.arrival_time),
    )
    self.running.remove(preempted_req)
    if preempted_req in scheduled_running_reqs:
        preempted_req_id = preempted_req.request_id
        scheduled_running_reqs.remove(preempted_req)
        token_budget += num_scheduled_tokens.pop(preempted_req_id)
        req_to_new_blocks.pop(preempted_req_id)
        scheduled_spec_decode_tokens.pop(preempted_req_id, None)
```

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L614–L625（连续节选）
else:
    preempted_req = self.running.pop()

self._preempt_request(
    preempted_req,
    scheduled_timestamp,
    drop_stale_output=self.requires_kv_delivery,
)
preempted_reqs.append(preempted_req)
if preempted_req == request:
    # No more request to preempt. Cannot schedule this request.
    break
```

### 3.2 抢占只释放 KV 引用并清零计算进度，依赖完整历史在后续轮次重算恢复

`_preempt_request()` 归还 KV 块与 encoder 缓存引用，把状态置为 `PREEMPTED`、将 `num_computed_tokens` 归零、清空草稿 token 并递增 `num_preemptions`，再经 `self.waiting.prepend_request(request)` 放回等待队列（L1314）。因为 `Request._all_token_ids` 完整保留了 Prompt 与此前已生成的全部输出 token，后续重新接纳时可先查前缀缓存，再按 `request.num_tokens - num_computed_tokens` 重算缺失部分并无缝续写。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：_preempt_request
# 源码范围：L1287–L1296（连续节选）
assert request.status == RequestStatus.RUNNING, (
    "Only running requests can be preempted"
)
self._free_request_blocks(request)
self.encoder_cache_manager.free(request)
self._inflight_prefills.discard(request)
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
if request.spec_token_ids:
    request.spec_token_ids = []
```

### 3.3 接纳门控借 full_sequence_must_fit 与 watermark 提前拦截过载，抢占当轮彻底禁入新请求

WAITING 路径调用 `allocate_slots()` 时将 `full_sequence_must_fit=self.scheduler_reserve_full_isl` 与 `has_scheduled_reqs=bool(self.running)` 传入 KV 管理器：前者确保 Chunked Prefill 下整段已知序列的块需求都能放得下，防止“首块放进去、后续块卡死”；`watermark` 则在 `self.running` 非空时要求空闲块扣除本次分配后仍保留 `int(watermark * num_blocks)` 余量。同时，只要本轮 `preempted_reqs` 非空，WAITING 接纳入口（L684 `if not preempted_reqs`）会被整段跳过。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L973–L985（连续节选）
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

## 4. 避坑点与最小抢占恢复推演

```text
RUNNING（64 Prompt + 16 Output：num_tokens=80, num_computed_tokens=79）
  → 本轮 KV 不足触发 _preempt_request：释放块引用，num_computed_tokens=0，status=PREEMPTED 回到 waiting
  → 后续某轮显存释放后重新接纳：get_computed_blocks 查前缀（假设块池空闲链表仍保留前 48 token）
  → 待重算量 = 80 - 48 = 32（连同未命中的 16 Prompt + 16 Output 一起 Prefill 恢复），随后继续生成第 17 个 token
```

**容易误解的点：**
- **抢占不等于请求中止或丢输出**：请求仍处于未完成态且完整保留已生成 token，对用户的唯一影响是延迟上升，不会丢失已生成内容。
- **`scheduler_reserve_full_isl=True` 只校验已知整段序列能否容纳**：它既不会强制本轮一次算完或立刻分配整个 Prompt 的所有块，也不会提前为未来未知的 `max_tokens` 输出预留空间。
- **`watermark` 不触发抢占，也不阻塞空载首请求**：仅当 `self.running` 非空且接纳 `WAITING`/`PREEMPTED` 请求时才施加空闲块余量要求。

## 5. 性能视角与自测

- **为什么 vLLM V1 默认只采用重算（Recompute）而放弃 CPU Swap**：PCIe 带宽（~32–64 GB/s）比 GPU HBM（2–3+ TB/s）低近两个数量级，把大模型数十层 KV 拷到主机内存再拷回不仅延迟高，还带来复杂的异步拷回同步与 Host 内存压力；相比之下，重算是 Compute-bound 的批量 Prefill，能吃满 GPU 矩阵算力、可借助 Prefix Caching 复用尚未淘汰的旧块、还能通过 Chunked Prefill 与正常 Decode 混批，在综合吞吐、延迟和架构简洁度上全面占优。
- **为什么本轮一旦发生抢占就必须立刻跳过 WAITING 接纳**：若刚踢掉老请求腾出少量空闲块，本轮末尾又把新请求放进来占满，下一轮老请求恢复或其余 RUNNING 请求继续增长时就会立刻再触发抢占，系统会陷入**抢占雪崩 / 活锁（Thrashing）**，有效吞吐断崖式下跌。
- **`watermark` 与 `scheduler_reserve_full_isl` 是用极少显存余量换取稳定 P99 延迟**：在显存利用率贴近 100% 时放行新请求几乎注定在几步 Decode 后诱发昂贵的重算抢占；预留少量 `watermark` 缓冲并校验完整输入长度，可把抖动挡在接纳门外。

**自测思考：**
1. 为什么在 `PRIORITY` 策略下抢占受害者可能需要回滚本轮 `token_budget` 并执行 `req_index -= 1`，而 `FCFS` 策略下却不需要这段回滚逻辑？
2. 开启 Prefix Caching 后，一个被抢占的请求在下一轮或几轮后重新接纳时，为什么有时根本不需要从头重算全部 100% 的 token？
3. 如果显式把 `scheduler_reserve_full_isl` 设为 `False` 并开启 Chunked Prefill，面对多条同时到达的超长 Prompt 会出现什么显存风险？

> [!note]- 参考答案
>
> 1. **遍历序与受害者位置的相对关系不同**：`FCFS` 策略永远 `self.running.pop()` 弹出列表最末尾的请求——因为 `while req_index < len(self.running)` 是从前向后遍历，队尾请求必然尚未在本轮被调度（除非弹到当前 `request` 自身），无需回滚；而 `PRIORITY` 策略按 `(priority, arrival_time)` 在整个 `running` 中选最差者，可能选到位于 `req_index` 之前、本轮已经分配好预算并加入了 `scheduled_running_reqs` 的请求，因此必须撤回其预算/块/索引偏移。
>
> 2. **释放引用不等同于抹除物理显存与哈希**：`_preempt_request()` 归还块引用后，带完整块哈希的物理块进入 `BlockPool` 空闲队列尾部等待 LRU 淘汰，其 GPU KV 数据并未被清零。只要在重新接纳前这些块还没被新请求借走覆写，重新进入 WAITING 接纳路径调用 `get_computed_blocks()` 时就能命中并零拷贝“复活”，只重算已被淘汰的后缀部分即可。
>
> 3. **过度接纳引发块池耗尽与频繁抢占抖动**：关闭 `scheduler_reserve_full_isl` 后，只要第 1 个小分块（如 256 token）能放进显存，调度器就会把多条 32K 超长 Prompt 一齐放进 `running`；但在随后几轮分块推进时，它们的总 KV 需求迅速超过全卡容量，被迫反复互相抢占重算，反而大幅拉低有效吞吐。

[章节目录](../README.md) · [上一篇：WAITING 接纳与连续批处理](03-Waiting-Admission-and-Continuous-Batching.md) · [下一篇：结果更新、判停与请求退场](05-Result-and-Completion.md)
