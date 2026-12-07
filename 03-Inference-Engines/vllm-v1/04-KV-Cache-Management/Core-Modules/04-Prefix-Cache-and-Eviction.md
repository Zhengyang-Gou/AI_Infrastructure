---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: false
---

# 04 · 前缀缓存与淘汰

## 1. 核心问题与设计动机

在多轮对话、Agent 工具调用与固定 System Prompt 场景下，大量请求的前几千个 token 完全一致。因为因果注意力（Causal Attention）中每个 token 的 K/V 只依赖它自己及之前的全部历史，只要两个请求从开头到第 $k$ 个完整块完全相同，其对应的 KV 物理数据就是数学等价的。

Prefix Cache 通过**链式块哈希（Chained Block Hash）**将“从第 0 个 token 到当前块”的完整前缀压缩成 $O(1)$ 查找键，让不同请求零拷贝复用同一物理块，同时在块被覆写时精准摘除旧哈希避免串味。本篇负责前缀身份、查找、登记与淘汰；引用计数维护归 02，容量分配归 03。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [kv_cache_utils.py](../../../../repos/vllm/vllm/v1/core/kv_cache_utils.py) | `hash_block_tokens`、`get_request_block_hasher` | 生成包含父哈希与隔离键的链式块哈希 |
| [kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/kv_cache_manager.py) | `get_computed_blocks` | 限制最大可命中长度并调用协调器查找前缀 |
| [single_type_kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/single_type_kv_cache_manager.py) | `FullAttentionManager.find_longest_cache_hit`、`cache_blocks` | 连续完整块命中查询与新满块哈希登记 |
| [block_pool.py](../../../../repos/vllm/vllm/v1/core/block_pool.py) | `get_cached_block`、`_maybe_evict_cached_block`、`evict_blocks` | 按 `(block_hash, group_id)` 索引查询与身份淘汰 |

## 3. 主干机制与关键代码

### 3.1 块身份必须串联父哈希与隔离键，防止不同上下文误复用

相同的一段 16 个 token，如果前面的历史前缀不同，其 K/V 数值完全不同；即使前缀相同，跨租户（`cache_salt`）、不同 LoRA 或多模态特征也不能混用。因此 `hash_block_tokens()` 将 `(parent_block_hash, curr_block_token_ids_tuple, extra_keys)` 一起哈希：

```python
# 文件：vllm/v1/core/kv_cache_utils.py
# 类：无（模块级函数）
# 函数：hash_block_tokens
# 源码范围：L617–L623（连续节选）
if not parent_block_hash:
    parent_block_hash = NONE_HASH

curr_block_token_ids_tuple = tuple(curr_block_token_ids)
return BlockHash(
    hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))
)
```

查找索引还额外带上 `group_id`，防止不同缓存分组间发生哈希碰撞。

### 3.2 命中上限强制留出最后 1 个 token，且从头遇到首个未命中即终止

即使整条 Prompt 的 KV 全在缓存里，模型仍必须对最后一个 token 跑一次前向才能产出首个采样 logits。因此 `get_computed_blocks()` 将 `max_cache_hit_length` 设为 `request.num_tokens - 1`；而 `find_longest_cache_hit()` 因为采用链式哈希，一旦第 $i$ 块未命中，后续所有块必然不匹配，直接 `break`：

```python
# 文件：vllm/vllm/v1/core/kv_cache_manager.py
# 类：KVCacheManager
# 函数：get_computed_blocks
# 源码范围：L259–L264（连续节选）
max_cache_hit_length = request.num_tokens - 1
computed_blocks, num_new_computed_tokens, num_uncached = (
    self.coordinator.find_longest_cache_hit(
        request.block_hashes, max_cache_hit_length
    )
)
```

```python
# 文件：vllm/vllm/v1/core/single_type_kv_cache_manager.py
# 类：FullAttentionManager
# 函数：find_longest_cache_hit
# 源码范围：L731–L739（连续节选）
# Phase 1: longest run of cached full blocks from the start. A missing
# block implies every later block misses too (chained hashes).
for block_hash in itertools.islice(full_block_hashes, max_length // block_size):
    cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
    if not cached_block:
        break
    for computed, cached in zip(computed_blocks, cached_block):
        computed.append(cached)
hit_length = len(computed_blocks[0]) * block_size
```

### 3.3 复用零拷贝共享物理 ID，淘汰只移除哈希身份不强制回收活跃块

完整块复用直接共享物理 `block_id` 并由 `allocate_slots` 调 `touch()` 增引用，不复制 GPU 数据。当空闲块被 `get_new_blocks()` 借作新内容时，`_maybe_evict_cached_block()` 从哈希表中摘除旧身份并发出块移除事件：

```python
# 文件：vllm/vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：_maybe_evict_cached_block
# 源码范围：L694–L700（连续节选）
evicted_hashes = self._remove_cached_block_hashes(block)
if not evicted_hashes:
    # The block doesn't have hash, eviction is not needed
    return False

self._emit_block_removed_events(evicted_hashes)
return True
```

## 4. 避坑点与块边界命中推演

给定 `block_size=16`，一条 32-token Prompt 对应的两个完整块均已缓存：

```text
最大可复用位置 = 32 - 1 = 31
完整块向下对齐 = floor(31 / 16) = 1 块（16 token）
结果：命中第 0 块（16 token），第 1 块全部 16 个 token 仍需重算以产出首 token logits
```

**容易误解的点：**
- **查询命中 ≠ 已锁定块引用**：`get_computed_blocks()` 仅返回候选块列表；直到 `allocate_slots()` 调 `touch()` 后引用才落账，在此之前若容量不足放弃接纳，不会泄漏引用。
- **登记哈希 ≠ GPU 已写完数据**：`allocate_slots()` 在 GPU 执行前就登记了新完整块哈希，安全复用依赖执行顺序约束。
- **淘汰身份 ≠ 释放活跃请求占用**：`evict_blocks()` 可令仍有 `ref_cnt > 0` 的块失去前缀查找身份，但绝不会把正在使用的块塞回空闲队列；`reset_prefix_cache()` 也要求仅剩 `null_block` 占用时才允许重置。
- **单组完整块规则不等于全部本地分支**：本地源码在细粒度多组场景下还支持部分尾块查找与 CoW 私有化重定向，但基础单组主线要求 `hash_block_size == block_size`。

## 5. 性能视角与自测

- **将长上下文 Prefill 复杂度从 $O(N^2)$ 压到近似 $O(1)$**：命中 8K 系统提示词前缀时，Prefill 仅需计算用户新增的几十个 token，TTFT 可从数百毫秒直降到十余毫秒，直接把原本 Compute-bound 的首字阶段变成轻量增量计算。
- **链式哈希 + `break` 截断将查找开销压至 $O(\text{命中块数})$**：请求入核心预处理时增量计算块哈希，查找阶段只需做少量字典查表，且遇首个 miss 立即短路，避免在长 Prompt 上浪费 CPU。
- **为什么 `block_size` 不能无脑调大**：块越大，最后一块因 `num_tokens - 1` 对齐浪费的重算量越大，且只要中间改了 1 个 token 整块即失效；默认 `block_size=16` 正是在 Attention Kernel 访存效率与前缀复用粒度之间的甜点折中。

**自测思考：**
1. 为什么 Prompt 长度刚好是 `block_size` 的整数倍（如 32）且全部已缓存时，仍然要重算最后整整 16 个 token？
2. 为什么多租户线上服务一定要传 `cache_salt`？如果把所有租户放进同一个 Prefix Cache 会有什么隐患？
3. 为什么说在多轮对话中，`block_size=16` 通常比 `block_size=64` 具有更高的前缀缓存命中率？

> [!note]- 参考答案
>
> 1. **必须留出至少 1 个 token 跑前向产出 logits，且单组主线按完整块向下对齐**：缓存里只保存 K/V 而不保存输出 logits，因此 `get_computed_blocks()` 强制设 `max_cache_hit_length = request.num_tokens - 1 = 31`；在基础单组完整块匹配规则下，可命中完整块数为 `floor(31 / 16) = 1` 块（16 token），所以第 2 块全部 16 个 token 必须重算。
>
> 2. **防范跨租户定时侧信道攻击（Timing Side-Channel）**：如果所有租户共用同一份无隔离的 Prefix Cache，恶意租户可以通过构造探测 Prompt 并测量 TTFT 耗时（极快代表命中缓存、较慢代表未命中），逐步反推出其他租户的机密系统提示词或业务上下文。将租户级 `cache_salt` 混入 `extra_keys` 后，不同租户的块哈希彻底隔离。
>
> 3. **块粒度越细，历史对话分叉点前的可复用边界越贴近真实公共前缀**：前缀缓存按完整块匹配，且块内只要最后 1 个 token 发生变化，整块哈希即完全失效。在多轮对话中，用户每轮追加或修改常发生在任意位置，`block_size=16` 最多只浪费 15 个公共 token 未成块，而 `block_size=64` 最多会白白丢掉 63 个已算好的公共前缀 token。

[章节目录](../README.md) · [上一篇：请求块与增量分配](03-Allocation-and-Request-Blocks.md) · [下一篇：释放与块账本](05-Release-and-Block-Ledger.md)
