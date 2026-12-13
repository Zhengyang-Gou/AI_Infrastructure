---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# 02 · 块池与引用计数

## 1. 核心问题与设计动机

PagedAttention + Prefix Caching 对底层块池提出了三个看似矛盾的性能要求：申请新块必须 $O(1)$、前缀命中 `touch()` 时必须能 $O(1)$ 把**空闲队列中间**的指定块摘出来、释放块时还要优先淘汰无前缀价值的块而尽量保留高价值缓存块。用普通 Python `list` 或 `deque` 做中间节点移除会退化成 $O(N)$，在高并发下拖垮主调度循环。

`BlockPool` 的解法是在启动期一次性创建全部 `KVCacheBlock` 对象，用侵入式双向链表 `FreeKVCacheBlockQueue` 支撑 $O(1)$ 任意位置摘除，并用 `(ref_cnt, block_hash)` 双维度管理块的活跃占用与缓存留存。本篇聚焦单块状态与块池借还；请求级需块数预测归 03，哈希匹配算法归 04。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [kv_cache_utils.py](../../../../repos/vllm/vllm/v1/core/kv_cache_utils.py) | `KVCacheBlock`、`FreeKVCacheBlockQueue` | 单块元数据与支持 $O(1)$ 中间移除的双向空闲链表 |
| [block_pool.py](../../../../repos/vllm/vllm/v1/core/block_pool.py) | `BlockPool.__init__`、`get_new_blocks`、`touch`、`free_blocks`、`get_usage` | 块借出、命中增引用、释放分流、缓存驱逐触发与利用率统计 |

| `KVCacheBlock` 字段 | 含义 |
| --- | --- |
| `block_id` | 对应的 GPU 物理存储槽整数标识（对象本身纯驻留 CPU） |
| `ref_cnt` | 当前活跃引用该块的请求数；`0` 表示处于空闲队列中 |
| `block_hash` | 登记的前缀查找身份；存在不代表当前有请求正在使用 |
| `prev/next_free_block` | 侵入式双向空闲链表指针，让 `remove(block)` 无需遍历查找 |
| `is_null` | `block_id=0` 占位块标记，严禁参与普通借还与淘汰 |

## 3. 主干机制与关键代码

### 3.1 `null_block` 启动即永久移出空闲队列，免于误借误放

初始化时，`FreeKVCacheBlockQueue` 会创建两个永不弹出的哨兵节点 `fake_free_list_head` / `fake_free_list_tail`（`kv_cache_utils.py` L222–L234），保证队列内任意真实块都必然有合法的 `prev`/`next` 指针，消除热路径上的头尾判空分支。随后 `BlockPool` 立即弹出 `block_id=0` 标记为 `is_null=True`：其 `ref_cnt` 始终保持 0 而不被维护，所有 `touch`/`free_blocks` 逻辑都显式跳过 `is_null`，统计显存利用率 `get_usage()` 时也会先将分母减 1（`self.num_gpu_blocks - 1`，`block_pool.py` L815–L818）：

```python
# 文件：vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：__init__
# 源码范围：L187–L191（连续节选）
# To represent a placeholder block with block_id=0.
# The ref_cnt of null_block is not maintained, needs special care to
# avoid freeing it.
self.null_block = self.free_block_queue.popleft()
self.null_block.is_null = True
```

### 3.2 `get_new_blocks` 从队首弹出并驱逐旧身份，`touch` 则原地锁住命中块

借出新块时直接从空闲队列头部取 `num_blocks` 个块；若启用前缀缓存，先调 `_maybe_evict_cached_block` 摘除该块残留的旧哈希身份，再把 `ref_cnt` 置为 1：

```python
# 文件：vllm/vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：get_new_blocks
# 源码范围：L658–L668（连续节选）
if num_blocks > self.get_num_free_blocks():
    raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

# In order to only iterate the list once, we duplicated code a bit
if self.enable_caching:
    for block in ret:
        self._maybe_evict_cached_block(block)
        assert block.ref_cnt == 0
        block.ref_cnt += 1
```

命中已有块时调用 `touch()`：若该块原本在空闲队列（`ref_cnt == 0`），通过双向链表指针 $O(1)$ 摘出；若本来已被其他请求持有（`ref_cnt > 0`），直接递增引用数，全程零 GPU 分配（可选的 `metrics_collector` 即 `KVCacheMetricsCollector`，用于在开启指标采样时记录块生命周期、空闲时长与复用间隔）：

```python
# 文件：vllm/vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：touch
# 源码范围：L710–L717（连续节选）
for block in blocks:
    # ref_cnt=0 means this block is in the free list (i.e. eviction
    # candidate), so remove it.
    if block.ref_cnt == 0 and not block.is_null:
        self.free_block_queue.remove(block)
    block.ref_cnt += 1
    if self.metrics_collector:
        self.metrics_collector.on_block_accessed(block)
```

### 3.3 `free_blocks` 按有无 `block_hash` 分流挂队首与队尾，天然保护高价值缓存

归还时仅当 `ref_cnt` 降为 0 才重入空闲队列。启用缓存时，**无 hash 的尾块插到队首（`prepend_n`）最先被下次借走，带 hash 的完整前缀块追加到队尾（`append_n`）最后才被淘汰**：

```python
# 文件：vllm/vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：free_blocks
# 源码范围：L728–L742（连续节选）
blocks_with_hash = []
blocks_without_hash = []
for block in ordered_blocks:
    block.ref_cnt -= 1
    if block.ref_cnt == 0 and not block.is_null:
        # When caching is disabled we always append for better
        # GPU cache locality from reusing recently used blocks
        if block.block_hash is None and self.enable_caching:
            blocks_without_hash.append(block)
        else:
            blocks_with_hash.append(block)

# Blocks without hash get evicted first - prepend them last to the tail
self.free_block_queue.prepend_n(blocks_without_hash)
self.free_block_queue.append_n(blocks_with_hash)
```

## 4. 避坑点与共享块状态推演

`ref_cnt` 与 `block_hash` 构成四个正交状态（不含 `null_block`）：

| `ref_cnt` | `block_hash` | 语义与去向 |
| ---: | --- | --- |
| `> 0` | 无 | 活跃使用中的未满尾块或未登记块 |
| `> 0` | 有 | 活跃使用中，同时可被新请求零拷贝共享 |
| `0` | 有 | 在空闲队列后部作为 LRU 淘汰候选，仍可被前缀命中“复活” |
| `0` | 无 | 在空闲队列前部，下次分配优先覆写 |

```text
共享块 P 已被请求 X 持有并登记 hash（ref_cnt=1）
  → Y 命中并 touch(P)：ref_cnt 1→2（不消耗空闲队列）
  → X 归还：ref_cnt 2→1（不入空闲队列）
  → Y 归还：ref_cnt 1→0（带 hash 追加至空闲队列尾部，数据仍可命中）
  → Z 再次命中并 touch(P)：O(1) 移出空闲队列，ref_cnt 0→1
```

**容易误解的点：**
- **`free_blocks()` 绝不清零 GPU KV 张量**：它只改 CPU 侧引用数和链表指针，GPU 显存槽由下次写入直接覆盖，正是这样才让 `ref_cnt=0` 的块还能保留前缀数据。
- **释放块并不总是追加到空闲队尾**：启用缓存时无 hash 块走 `prepend_n` 插队首，只有关闭缓存或带 hash 块才走 `append_n`。
- **不能仅凭 `ref_cnt == 0` 认定块可借**：`null_block` 的 `ref_cnt` 同样为 0，必须检查 `not block.is_null`。

## 5. 性能视角与自测

- **全路径 $O(1)$ + 零对象分配**：所有 `KVCacheBlock` 在启动期预创建并循环复用，运行期既不频繁 `malloc`/GC Python 对象，又靠侵入式链表保证 `popleft`、`remove`、`prepend`、`append` 均为严格 $O(1)$，不给 CPU 调度循环添抖动。
- **双端插入等价于零成本的优先级 LRU**：无价值尾块（无法前缀命中）放在队首立刻复用，带 hash 的完整块放在队尾按释放时间自然形成 LRU 淘汰序；关闭缓存时全部放队尾则提升最近释放块在 GPU L2/TLB 中的局部性。
- **单循环合并驱逐与加引用**：`get_new_blocks` 注释专门提到为避免遍历两次列表而展开分支，体现热路径上对 Python 循环开销的极致压缩。
- **借 `ref_cnt` 以 $O(\text{块数})$ 判定全批次公共前缀（Cascade Attention）**：`FullAttentionManager.get_num_common_prefix_blocks()`（[single_type_kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/single_type_kv_cache_manager.py) L821–L829）无需遍历全 batch 逐条比对 token，只需任选一条运行请求从第 0 块往后扫，凡满足 `block.ref_cnt == len(self.req_to_blocks)` 即代表当前所有持有 KV 块的请求都共享该物理块，遇首个不等即 `break`，直接为执行侧 Cascade Attention 提供共享前缀长度。

**自测思考：**
1. 为什么 `FreeKVCacheBlockQueue` 要把 `prev/next_free_block` 指针直接放在 `KVCacheBlock` 上，而不是用标准 `collections.deque`？
2. 为什么释放块时要把“无 hash 的块”插到队首、“有 hash 的块”追加到队尾？如果反过来会有什么性能后果？
3. 当一个已经被其他活跃请求引用的前缀块再次被新请求 `touch()` 时，空闲队列长度会减少吗？为什么？

> [!note]- 参考答案
>
> 1. **为了在前缀命中 `touch()` 时实现 $O(1)$ 中间节点摘除**：标准 `collections.deque` 只支持两端 $O(1)$ 弹出，按对象从队列中间 `remove(block)` 需要 $O(N)$ 线性遍历；在拥有数万块的块池里，高频前缀命中会让主调度循环迅速退化。侵入式双向链表指针直接挂在 `KVCacheBlock` 上，已知块对象即可 $O(1)$ 修改前后指针完成摘除。
>
> 2. **让无复用价值的尾块最先被覆写、高价值完整前缀块存活最久**：`get_new_blocks()` 总是从空闲队列头部取块；把无 hash 的半满尾块放队首，能确保下次分配优先复用它们，而带 hash 的完整前缀块放队尾按 LRU 自然淘汰。如果反过来，新请求每次分配都会立刻把刚释放的完整前缀块覆盖掉，Prefix Cache 命中率将断崖式暴跌。
>
> 3. **不会减少**：已被其他活跃请求引用的块满足 `ref_cnt > 0`，它本来就不在 `free_block_queue` 中。`touch()` 只在 `block.ref_cnt == 0 and not block.is_null` 时才执行 `free_block_queue.remove(block)`；对活跃共享块它仅执行 `block.ref_cnt += 1`，既不消耗空闲块，也不增加 GPU 显存占用。

[章节目录](../README.md) · [上一篇：规格、分组与容量](01-Spec-Groups-and-Capacity.md) · [下一篇：请求块与增量分配](03-Allocation-and-Request-Blocks.md)
