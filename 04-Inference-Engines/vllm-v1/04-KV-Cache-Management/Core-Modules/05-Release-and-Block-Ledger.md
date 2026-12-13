---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# 05 · 释放与块账本

## 1. 核心问题与设计动机

请求结束或被抢占时，KV 块回收面临两个棘手的工程问题：其一，在异步调度或远端 KV 传输（PD 分离）场景下，调度侧已经决定让请求退出，但 GPU 前向或 RDMA 发送可能尚未结束——如果立刻归还块引用，新请求借走同一个物理槽就会直接覆写正在读写的数据；其二，一条请求持有多块前缀时，释放顺序会直接决定哪些块先被淘汰。

`KVCacheManager` 将释放拆为**“移出请求账本（`pop_blocks_for_free`）”与“逆序交还引用（`free_blocks`）”**两步，既支持同步路径即时释放，又支持异步路径延迟归还。本篇以释放指令为输入，核对账本退出、延迟归还契约与完整案例 B；判停与抢占决策归 03。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/kv_cache_manager.py) | `free`、`pop_blocks_for_free`、`allocate_slots`（窗口回收点） | 编排同步/延迟释放与安全位置窗口回收 |
| [kv_cache_coordinator.py](../../../../repos/vllm/vllm/v1/core/kv_cache_coordinator.py) | `free`、`pop_blocks_for_free`、`remove_skipped_blocks` | 向各分组下发释放指令并汇总待归还块 |
| [single_type_kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/single_type_kv_cache_manager.py) | `pop_blocks_for_free`、`free` | 移除请求账本并按逆序交还给 `BlockPool` |

## 3. 主干机制与关键代码

### 3.1 同步释放先摘账本，再逆序归还让尾部块先进入可淘汰位置

`pop_blocks_for_free()` 清除请求在 `req_to_blocks`、`num_cached_block` 与部分命中跟踪表（`_partial_hit_reqs`，供混合/细粒度部分块 CoW 重定向使用，主线单组满块路径为空）中的全部记录并返回块列表（此时引用数尚未减少）；随后 `free()` 刻意用 `reversed(...)` 逆序交给 `BlockPool.free_blocks()`，让尾部块先入空闲队列、公共前缀头部块更靠后淘汰：

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：pop_blocks_for_free
# 源码范围：L513–L517（连续节选）
# Default to [] in case a request is freed (aborted) before alloc.
req_blocks = self.req_to_blocks.pop(request_id, [])
self.num_cached_block.pop(request_id, None)
self._partial_hit_reqs.pop(request_id, None)
return req_blocks
```

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：free
# 源码范围：L519–L527（连续节选）
def free(self, request_id: str) -> None:
    """
    Free the blocks for the request.

    Args:
        request_id: The request ID.
    """
    # Free blocks in reverse order so that the tail blocks are freed first.
    self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))
```

### 3.2 延迟归还与滑窗回收均以“扣除在途量”守住显存读写安全

当启用远端 KV 传输或异步在途工作时，调用方通过 `KVCacheManager.pop_blocks_for_free()` 先把请求移出调度账本，同时保留 `ref_cnt` 不变，待传输或 GPU 执行确认完成后再统一调用 `BlockPool.free_blocks()`。

同样，在支持窗口丢弃的缓存（如滑窗注意力）中，`allocate_slots()` 触发 `remove_skipped_blocks()` 时必须扣除 `request.num_in_flight_tokens`，防止依据乐观前推的 `num_computed_tokens` 提前回收仍在被 GPU 读取的块：

```python
# 文件：vllm/v1/core/kv_cache_manager.py
# 类：KVCacheManager
# 函数：allocate_slots
# 源码范围：L504–L508（连续节选）
self.coordinator.remove_skipped_blocks(
    request.request_id,
    max(0, total_computed_tokens - request.num_in_flight_tokens),
    num_prompt_tokens=request.num_prompt_tokens,
)
```

## 4. 避坑点与案例 B：完整的块账本

条件：一条 600-token Prompt，`block_size=16`，单组 `FullAttention`，无前缀命中与额外预留；外部给定三轮计算量为 **256 / 256 / 88**（仅统计 Prompt KV 写入，不含后续 Decode）：

| 轮次 | 本轮新覆盖位置 | 累计覆盖位置 | 请求持有块数 | 本轮新增块 | 块内有效范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 256 | 256 | 16 | 16 | 16 个满块 |
| 2 | 256 | 512 | 32 | 16 | 32 个满块 |
| 3 | 88 | 600 | 38 | 6 | 37 个满块 + 尾块 8 个有效槽 |

```text
公式：总块数 = ceil(累计位置 / 16)，本轮新增 = 总块数 - 已有块数
第 3 轮：ceil(600 / 16) - 32 = 38 - 32 = 6（其中仅 5 个变为新满块，第 38 块为半满尾块）
```

设分配到的 38 个物理块代称为 `P0…P37`（真实物理 ID 无需连续，且不含 `0` 号 `null_block`）。写入结算后调用 `free()` 释放：

| 对象 | 释放后的状态 |
| --- | --- |
| `req_to_blocks[req]` | 已删除（账本退出） |
| `P0…P36`（37 个满块） | `ref_cnt` 归零，保留完整块哈希并逆序追加至空闲队列尾部，作为前缀缓存候选 |
| `P37`（半满尾块） | `ref_cnt` 归零，无完整块哈希，插至空闲队列头部优先借给新请求 |
| GPU KV 大张量 | 继续常驻显存，仅逻辑所有权归还，不触发 GPU 释放 |

**容易误解的点：**
- **`pop_blocks_for_free()` 不等于块已可借**：它只是把请求从账本删掉，若忘记后续调用 `free_blocks()` 会导致永久显存块泄漏。
- **共享块释放后未必进入空闲队列**：若 `P0…P36` 中有公共前缀块正被其他请求引用，减 1 后 `ref_cnt > 0`，不会入空闲队列。
- **请求释放 ≠ 释放 GPU 显存**：显存始终被静态大张量占满，释放只是让物理槽位回到空闲链表循环复用。

## 5. 性能视角与自测

- **逆序释放精准保护高价值公共前缀**：多条请求共享越靠前的块（如 System Prompt）复用率越高，越靠后的对话尾部越独特。`reversed()` 让尾块先进入空闲队列前端被淘汰，头部公共前缀留在队尾存活最久，直接拉升长周期线上服务的前缀缓存命中率。
- **账本与引用解耦是 PD 分离与异步调度的显存安全前提**：通过 `pop_blocks_for_free()` 实现“请求先退场不占名额、物理块后归还不被踩脏”，避免了为等远端 KV 传输完成而阻塞整个调度主循环。
- **静态大张量 + 逻辑归还彻底消除 `cudaFree` 同步停顿**：CUDA 动态释放显存常伴随全局同步或内存池碎片整理抖动，逻辑归还使释放耗时稳定在微秒级 CPU 链表操作。

**自测思考：**
1. `free()` 中为什么要刻意使用 `reversed(self.pop_blocks_for_free(request_id))` 逆序释放，而不是正序释放？
2. 案例 B 中第 3 轮新增了 6 个块，为什么只有 5 个新增满块？释放后 `P37` 与 `P0…P36` 在空闲队列里的位置有何不同？
3. 在开启异步调度或 PD 分离（远端 KV 传输）时，为什么不能在请求判停的瞬间立刻调 `BlockPool.free_blocks()`？

> [!note]- 参考答案
>
> 1. **结合空闲队列 FIFO 淘汰序，让尾部块先淘汰、公共前缀块最后淘汰**：`free_blocks()` 将带 hash 的块依次 `append_n` 追加到空闲队列尾部，而新分配从队首取块。逆序释放使该请求的尾块最先入队（靠向队首、先被淘汰），越靠近 Prompt 开头的公共前缀块（如 System Prompt）越晚入队（留在队尾、存活最久），显著提升长期前缀缓存命中率。
>
> 2. **第 38 块只填了 8/16 个槽位，尚未成满块**：600 个 token 除以 16 得 `37 × 16 + 8`，第 3 轮总块数从 32 增至 38（新增 6 块），其中 `P32…P36` 共 5 块填满登记了完整块哈希，而尾块 `P37` 仅含 8 个有效 token 没有块哈希。释放时，`P37` 因无哈希走 `prepend_n` 插到空闲队列**头部**最先借出覆写，`P0…P36` 因带哈希按逆序走 `append_n` 追加到空闲队列**尾部**保留前缀复用。
>
> 3. **防止正在读写同一物理槽的在途任务发生数据踩踏**：异步调度下上一批 GPU 前向可能还没写完该请求的 KV 块，PD 分离下后台 KVConnector 可能正在通过 RDMA 把该请求的 KV 块发给 Decode 节点；此时必须先用 `pop_blocks_for_free()` 摘出调度账本、维持 `ref_cnt > 0` 锁住物理块，等 GPU 步或异步传输确认完成后再真正调 `free_blocks()` 归还。

[章节目录](../README.md) · [上一篇：前缀缓存与淘汰](04-Prefix-Cache-and-Eviction.md) · [下一篇：混合架构与特种缓存（进阶）](06-Hybrid-and-Special-KV-Caches.md)
