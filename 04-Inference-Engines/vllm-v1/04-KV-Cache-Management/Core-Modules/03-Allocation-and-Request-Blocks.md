---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# 03 · 请求块与增量分配

## 1. 核心问题与设计动机

Continuous Batching 与 Chunked Prefill 意味着一条请求的序列长度会在数十甚至上千轮中逐步增长：首轮可能命中部分前缀再算一个分块，后续每轮 Decode 只新增 1 个 token（每满 16 个 token 才跨入一个新块）。如果每轮都整条序列重算分配或试探失败后留下脏引用，既浪费 CPU 又容易引发显存泄漏。

`KVCacheManager.allocate_slots()` 采用**“先全量预测可用余量 → 通过后再原子式接入命中块并增量追加新块”**的两段式策略，确保每次分配只补差额、失败则干净返回 `None`。本篇以调度器给定的新计算量与命中块为输入，输出新增块集合或 `None`；抢占策略归 03，哈希匹配算法归 04。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/kv_cache_manager.py) | `allocate_slots`、`get_blocks`、`get_block_ids` | 计算目标槽位范围、检查总余量、编排接入与哈希登记 |
| [kv_cache_coordinator.py](../../../../repos/vllm/vllm/v1/core/kv_cache_coordinator.py) | `UnitaryKVCacheCoordinator` | 汇总单组/多组的需块数预测并协调执行分配 |
| [single_type_kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/single_type_kv_cache_manager.py) | `req_to_blocks`、`get_num_blocks_to_allocate`、`allocate_new_blocks` | 维护每请求块账本、计算需占空闲块数并从块池借出新块 |

| 关键变量 | 含义 |
| --- | --- |
| `req_to_blocks[request_id]` | 单个缓存分组内，该请求已持有的有序 `KVCacheBlock` 引用列表 |
| `num_new_tokens` | 本轮调度要求计算并写入 KV 的新 token 数 |
| `new_computed_blocks` | 刚查到的本地前缀命中块，尚未接入 `req_to_blocks` 与增引用 |
| `num_tokens_need_slot` | 旧进度 + 命中 + 本轮新计算 + 额外前瞻（lookahead）合成的目标覆盖长度 |

## 3. 主干机制与关键代码

### 3.1 目标槽位范围由累计进度封顶 `max_model_len`，增量只补已有块之后的差额

`allocate_slots()` 将一条请求的 token 序列按来源与状态划分为五段（对应 `kv_cache_manager.py` L392–L410）：

```text
| < comp > | < new_comp > | < ext_comp > | < new > | < lookahead > |
└──────────┴──────────────┘ └────────────┘ └───────┴───────────────┘
  本地已算     本轮本地命中      远端连接器      本轮待算与投机前瞻
  (已有引用)  (待 touch 锁住)   (需借块承接)    (均需分配物理槽位)
```

主线单机非投机场景下 `ext_comp = 0`、`num_lookahead_tokens = 0`，`allocate_slots()` 先把历史已算、前缀命中与本轮新算合成为 `num_tokens_need_slot`，请求需要的总逻辑块数为 `ceil(num_tokens_need_slot / block_size)`：

```python
# 文件：vllm/v1/core/kv_cache_manager.py
# 类：KVCacheManager
# 函数：allocate_slots
# 源码范围：L490–L493（连续节选）
num_tokens_main_model = total_computed_tokens + num_new_tokens
num_tokens_need_slot = min(
    num_tokens_main_model + num_lookahead_tokens, self.max_model_len
)
```

### 3.2 容量检查不仅算新块，还必须把“待从空闲队列复活的命中块”计入消耗

最容易遗漏的边界是**空闲命中块（evictable blocks）**：如果命中块当前 `ref_cnt == 0`，它正躺在 `free_block_queue` 里；一旦被本请求 `touch()` 锁住，可用空闲块数就会同步减 1。因此 `get_num_blocks_to_allocate()` 必须把 `num_new_blocks` 与 `num_evictable_blocks` 相加后再对比可用余量：

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：get_num_blocks_to_allocate
# 源码范围：L215–L230（连续节选）
# Among the `new_computed_blocks`, the first `num_skipped_blocks` worth
# of blocks are skipped; `num_req_blocks` of those may already be in
# `req_to_blocks`, so only skip the remainder from `new_computed_blocks`.
num_skipped_new_computed_blocks = max(0, num_skipped_blocks - num_req_blocks)

# If a computed block is an eviction candidate (in the free queue and
# ref_cnt == 0), it will be removed from the free queue when touched by
# the allocated request, so we must count it in the free-capacity check.
num_evictable_blocks = self._get_num_evictable_blocks(
    new_computed_blocks[num_skipped_new_computed_blocks:]
)
if self._has_partial_local_hit(new_computed_blocks, num_local_computed_tokens):
    # Reserve the extra block that allocate_new_blocks pulls for the
    # partial-hit CoW redirect.
    num_new_blocks += 1
return num_new_blocks + num_evictable_blocks
```

> 节选末尾的 `_has_partial_local_hit` 分支用于混合/细粒度缓存命中半个大块时多预留 1 块做 Copy-on-Write 私有化重定向；主线单组满块匹配中该分支始终为 `False`。

此外，预检门槛中的 `watermark_blocks` 并非无条件叠加：源码仅在 **`has_scheduled_reqs=True` 且请求处于 `WAITING` 或 `PREEMPTED` 状态**时才加上水位线（`kv_cache_manager.py` L463–L470）——既避免正在 `RUNNING` 的解码请求被水位线卡死，又保证系统空闲时单条超长请求仍可被放行而不至于饿死。

### 3.3 余量通过后必须“先 `touch` 命中块、再借新块”，最后预登记完整块哈希

检查通过后，执行顺序有一条**硬性不变量**：必须先经 `allocate_new_computed_blocks()` → `add_local_computed_blocks()` 对所有命中块调用 `touch()` 并拼入 `req_to_blocks`，**把它们从 `free_block_queue` 摘除锁定后**，才能调用 `allocate_new_blocks()` 从队首借出增量新块（`kv_cache_manager.py` L529–L547）。否则新借块从队首弹出时，可能直接把本请求刚命中的 `ref_cnt == 0` 前缀块驱逐覆写掉：

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：allocate_new_blocks
# 源码范围：L359–L369（连续节选）
req_blocks = self.req_to_blocks[request_id]
num_required_blocks = cdiv(num_tokens, self.block_size)
num_new_blocks = num_required_blocks - len(req_blocks)
if num_new_blocks <= 0:
    return cow_blocks
else:
    new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
    req_blocks.extend(new_blocks)
    if self._record_new_block_ids:
        self.new_block_ids.extend(b.block_id for b in new_blocks)
    return cow_blocks + new_blocks
```

> 注：节选中 `cow_blocks` 在主线满块路径下为空列表；`_record_new_block_ids` 仅在含 Mamba 层或混合精度 KV Cache（`needs_kv_cache_zeroing=True`）时启用，用于把新借块 ID 交给 Worker 预先清零（单组同精度 `FullAttention` 默认为 `False`，详见 [06 混合架构与特种缓存](06-Hybrid-and-Special-KV-Caches.md)）。

启用前缀缓存（且未设 `delay_cache_blocks=True`）时，`allocate_slots()` 随后调用 `cache_blocks()` 为新填满的完整块登记哈希，但**必须用 `request.num_tokens` 封顶**（`kv_cache_manager.py` L559–L563），确保未验证的投机草稿 token 与异步占位绝不会提前写入前缀缓存：

```python
# 文件：vllm/v1/core/kv_cache_manager.py
# 类：KVCacheManager
# 函数：allocate_slots
# 源码范围：L559–L563（连续节选）
num_tokens_to_cache = min(
    total_computed_tokens + num_new_tokens,
    request.num_tokens,
)
self.coordinator.cache_blocks(request, num_tokens_to_cache)
```

## 4. 避坑点与最小增量算例

设 `block_size=16`，请求已持有 `[P, Q]` 共 2 块（覆盖 32 槽），本轮需覆盖到第 40 个 token，无命中与预留：

```text
总需块数 = ceil(40 / 16) = 3；已有 2 块 → 仅需新增 1 块 R
req_to_blocks 更新：[P, Q] → [P, Q, R]
allocate_slots 返回新增块 [R]；完整块表 [P, Q, R] 通过 get_block_ids() 获取
```

**容易误解的点：**
- **返回空集合 `[]` ≠ 返回 `None`**：当本轮新算 token 仍落在已有尾块的剩余槽内时，`num_new_blocks <= 0` 返回空集合表示**分配成功且无需新块**；只有返回 `None` 才表示容量不足分配失败。
- **`allocate_slots` 返回的是“增量新块”，不是请求完整块表**：上游 `SchedulerOutput.CachedRequestData` 正是借此只传增量块 ID，压缩跨进程通信体积。
- **分配失败并不意味着块池完全为 0**：调用方传入的 `watermark`、额外 `reserved_blocks` 或 `full_sequence_must_fit` 门槛都可能让它在仍有空闲块时提前返回 `None`。
- **滑窗场景下 `allocate_slots` 并非严格无副作用**：在最终余量检查前，滑窗/混合缓存分支可能先清理已离开窗口的安全旧块（基础 `FullAttention` 无此分支）。

## 5. 性能视角与自测

- **增量分配直接决定 Decode 步的 CPU 低开销**：在 `block_size=16` 下，一条 Decode 请求平均每 16 步有 15 步命中 `num_new_blocks <= 0` 快速路径，零块池操作、零 `new_block_ids` 传输，极大压低高并发下的调度与通信开销。
- **先测后借消除半途回滚成本**：在多组混合缓存或大 Prompt 一次申请数十块时，先统一算清所有组需消耗的空闲块数再一次性借出，避免借到一半才发现不足而触发昂贵的回滚操作。
- **为什么命中 `ref_cnt > 0` 的共享块最省显存**：已被其他活跃请求锁住的前缀块不在空闲队列中，`num_evictable_blocks` 为 0，新请求零额外显存成本即可直接共享，是系统提示词高并发放大的核心来源。

**自测思考：**
1. 为什么在容量预检时，命中一个 `ref_cnt == 0` 的前缀块必须计入消耗，而命中 `ref_cnt > 0` 的前缀块不需要？
2. 为什么 `allocate_slots()` 只返回本轮新增的块，而不是每次都返回请求完整的块列表？这对后续 `SchedulerOutput` 和 Worker 有什么性能意义？
3. `full_sequence_must_fit=True` 时，它是在检查什么？会提前把未来所有输出 token 的块都分配出来吗？

> [!note]- 参考答案
>
> 1. **它是否正躺在 `free_block_queue` 里被计入了当前可用空闲数**：`ref_cnt == 0` 的命中块目前正位于空闲队列中，属于 `get_num_free_blocks()` 的一部分；一旦被本请求 `touch()` 复活，它会立刻从空闲队列移出使可用块数减 1，因此必须计入 `num_evictable_blocks`。而 `ref_cnt > 0` 的活跃共享块本就不在空闲队列里，`touch()` 不减少可用空闲数。
>
> 2. **配合 `CachedRequestData` 增量协议把 Decode 通信压到最低**：`block_size=16` 下，一条 Decode 请求每 16 步有 15 步无需新块（`allocate_slots()` 返回空集合 `[]`），仅跨块那 1 步返回 1 个新块 ID。只传增量让 `SchedulerOutput` 不必每轮重复序列化整条长序列的数百个块 ID，Worker 也只需原地追加单个槽位，省下大量 IPC 与 CPU 开销。
>
> 3. **只校验“当前已知整段序列”所需的总块数是否能装进块池，绝不预分配未来输出**：在启用 Chunked Prefill 接纳新请求时，`full_sequence_must_fit=True` 检查的是当前已有的完整 `request.num_tokens`（即整个 Prompt，若为抢占恢复还含已生成输出）能否放下，防止只看首块放行导致后续分块卡死；但它本轮仍只按 `num_tokens_need_slot` 实际借出当前分块所需的块，也不会为未知的 `max_tokens` 未来输出提前占坑。

[章节目录](../README.md) · [上一篇：块池与引用计数](02-Block-Pool-and-References.md) · [下一篇：前缀缓存与淘汰](04-Prefix-Cache-and-Eviction.md)
