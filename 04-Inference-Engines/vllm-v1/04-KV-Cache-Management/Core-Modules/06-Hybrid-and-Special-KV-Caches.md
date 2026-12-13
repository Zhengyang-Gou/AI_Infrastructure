---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# 06 · 混合架构与特种缓存（进阶）

> **边界说明**：前五篇沿单组 `FullAttention` 固定主线闭合；本篇为 vLLM V1 进阶扩展，聚焦多缓存分组混合模型（如 Gemma 2/3、DeepSeek MLA、Attention + Mamba 混合架构）如何共用同一套 `BlockPool` 完成页统一、多组前缀对齐、窗口回收与部分块 CoW 重定向。

## 1. 核心问题与设计动机

现代大模型早已不再是“所有层完全一致的 Full Attention”：
- **滑动窗口混合（Full + SWA，如 Gemma 2/3）**：部分层只看最近 $W$ 个 token，窗口外的旧块应在请求运行期间尽早回收，而非等到请求结束；
- **低秩潜向量缓存（MLA，如 DeepSeek-V3/R1）**：K 与 V 压缩为单份潜向量，不再有 `2 ×` 系数，单块字节形态不同；
- **注意力 + 状态空间混合（Attention + Mamba）**：Mamba 层存的是固定形状的循环状态（`conv_state` / `ssm_state`），大小不随 `block_size` 线性增长，且只需保留极少数检查点状态块。

如果为每种层各自切分一块静态显存池，不仅比例极难手调，还会造成严重的跨池显存碎片。vLLM V1 的解法是：**启动期把所有异构层的物理页统一到同一个 `page_size_bytes`，运行期共用一个 `BlockPool`，再由 `HybridKVCacheCoordinator` 协调多个 `SingleTypeKVCacheManager` 子类各自维护不同的块表语义。**

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [kv_cache_interface.py](../../../../repos/vllm/vllm/v1/kv_cache_interface.py) | `MLAAttentionSpec`、`SlidingWindowSpec`、`MambaSpec`、`KVCacheConfig.needs_kv_cache_zeroing` | 定义特种层单页字节成本、最大占用与跨组复用清零条件 |
| [kv_cache_utils.py](../../../../repos/vllm/vllm/v1/core/kv_cache_utils.py) | `unify_kv_cache_spec_page_size`、`get_kv_cache_groups` | 通过放大 `block_size` 或页对齐 padding 将异构层统一到相同物理页大小 |
| [kv_cache_coordinator.py](../../../../repos/vllm/vllm/v1/core/kv_cache_coordinator.py) | `HybridKVCacheCoordinator.find_longest_cache_hit` | 用单调收敛的不动点迭代算出所有分组一致有效的前缀命中长度 |
| [single_type_kv_cache_manager.py](../../../../repos/vllm/vllm/v1/core/single_type_kv_cache_manager.py) | `SlidingWindowManager`、`MambaManager`、`_remove_blocks_in_range`、`_apply_cow` | 滑窗旧块 `null_block` 替换回收、Mamba 状态块管理与部分命中 CoW 重定向 |

## 3. 主干机制与关键代码

### 3.1 页大小统一：宁可放大 `block_size`，必要时再做 `page_size_padded`

多组共用同一个 `BlockPool` 的唯一前提是**所有缓存组的单页字节数 `page_size_bytes` 完全相等**。`unify_kv_cache_spec_page_size()` 找出全模型最大的页大小 `max_page_size`，再分三种情况对齐其余层：

1. **整除放大 `block_size`（零显存浪费）**：若普通注意力层页大小能整除 `max_page_size`，按倍数 `ratio = max_page_size // layer_page_size` 直接放大该层的 `block_size`；
2. **`MambaSpec` 只能做 padding**：Mamba 的页大小由固定状态张量形状决定，与 `block_size` 无关，只能设置 `page_size_padded = max_page_size`；
3. **非整除注意力层按后端能力 padding**：仅当后端支持按 block stride 寻址（`indexes_kv_by_block_stride=True`）时允许 padding，否则抛出 `NotImplementedError` 交由上层回退：

```python
# 文件：vllm/v1/core/kv_cache_utils.py
# 类：无（模块级函数）
# 函数：unify_kv_cache_spec_page_size
# 源码范围：L1096–L1122（连续节选）
max_page_size = max(page_sizes)
new_kv_cache_spec = {}
for layer_name, layer_spec in kv_cache_spec.items():
    if layer_spec.page_size_bytes == max_page_size:
        new_kv_cache_spec[layer_name] = layer_spec
    elif isinstance(layer_spec, MambaSpec):
        # MambaSpec's page size is determined by its state shapes and does
        # not scale with block_size, so pad the page instead. This is the
        # same padding mechanism the platform uses to align Mamba pages
        # with the main model's attention page size; it is needed here
        # when another layer (e.g. from a draft model) has a larger page
        # than the already-aligned Mamba page.
        new_spec: KVCacheSpec = replace(layer_spec, page_size_padded=max_page_size)
        assert new_spec.page_size_bytes == max_page_size
        new_kv_cache_spec[layer_name] = new_spec
    else:
        layer_page_size = layer_spec.page_size_bytes
        if max_page_size % layer_page_size == 0:
            ratio = max_page_size // layer_page_size
            new_block_size = layer_spec.block_size * ratio
            new_spec = replace(layer_spec, block_size=new_block_size)
        elif (
            isinstance(layer_spec, AttentionSpec)
            and layer_spec.indexes_kv_by_block_stride
        ):
            new_spec = replace(layer_spec, page_size_padded=max_page_size)
```

### 3.2 `HybridKVCacheCoordinator`：单调递减的不动点迭代对齐多组前缀命中

混合模型中各分组的前缀规则不同（FullAttention 从左向右连续匹配、SWA 从右向左找窗口长度的连续块、Mamba 从右向左找最近一个状态检查点），而且某组的物理块可能比另一组更早被淘汰。如果各组命中长度不一致，就会出现“注意力层跳过了前 1024 token、Mamba 层却只命中 512 token”的错位灾难。

`HybridKVCacheCoordinator.find_longest_cache_hit()` 用一个**单调递减、下界为 0 的不动点循环**解决对齐：
- 初始候选 `hit_length = max_cache_hit_length`，依次询问每个注意力类型分组；
- 任一分组若返回更短的 `_new_hit_length`，则收紧候选长度并在下轮重新核对所有分组；
- **两个关键加速**：① `FullAttentionSpec` 满足向下封闭性（命中前 $N$ 块就必然命中任意更短前缀），整个循环只查一次块池，后续仅做切片截断；② 若是 `1 个 FullAttention + 1 个其他类型` 的简单混合（`is_simple_hybrid`），只需 1 轮即可收敛；
- 循环结束后还会把 `longest_hit_length - hit_length` 作为 `num_uncached_common_prefix_tokens` 返回，供上层固定 `shared_prefix_boundary`，防止稀疏保留策略把跨请求共享前缀分叉点漏存。

```python
# 文件：vllm/v1/core/kv_cache_coordinator.py
# 类：HybridKVCacheCoordinator
# 函数：find_longest_cache_hit
# 源码范围：L727–L745（连续节选）
while True:
    curr_hit_length = hit_length

    for idx, (spec, group_ids, manager_cls, use_eagle) in enumerate(
        self.attention_groups
    ):
        first_group_id = group_ids[0]
        # DCP/PCP shard each block's KV across ranks, so the manager's
        # effective block size may exceed the spec's.
        group_block_size = self.single_type_managers[first_group_id].block_size
        cached_blocks = hit_blocks_by_group[first_group_id]
        if isinstance(spec, FullAttentionSpec) and cached_blocks is not None:
            # Full attention is downward-closed: we only need to look
            # up cached blocks once; on subsequent iterations just trim
            # to the (reduced) current hit length.
            curr_hit_length = min(
                curr_hit_length, hit_length_by_group[first_group_id]
            )
            continue
```

### 3.3 三类特种缓存的差异：SWA、MLA 与 Mamba

| 特种类型 | 存储形态与页大小公式 | 运行期生命周期与前缀匹配特征 |
| --- | --- | --- |
| **SWA** (`SlidingWindowManager`) | 与普通 Attention 同为 K/V，但有效上下文封顶于 `sliding_window` | 滑出窗口的头部块经 `remove_skipped_blocks()` 提前归还并填 `null_block` 占位；前缀查找**从右向左**找连续 `sliding_window_contiguous_blocks` 块，窗口之前全填 `null_block` |
| **MLA** (`MLAAttentionSpec`) | 仅存单份低秩潜向量 + RoPE（无 `2 ×` 系数，`kv_cache_interface.py` L408–L426，支持自定义 FP8 布局如 656B/token） | 继承自 `FullAttentionSpec`，运行期直接复用 `FullAttentionManager` 的满块前缀与回收规则 |
| **Mamba** (`MambaManager`) | `shapes × dtypes` 之和，由固定循环状态张量决定、与 `block_size` 无关（`kv_cache_interface.py` L719–L727） | 3 种缓存模式：`none`（无前缀复用，仅留 1 态块）、`align`（按 `block_size` 对齐检查点，在途最多常驻 `2 + num_speculative_blocks` 块，旧态块置 `null_block`）、`all`（每块均留检查点）；前缀查找**从右向左**命中单个最近状态块即可，之前全填 `null_block` |

**滑窗旧块运行期回收**的核心在 `_remove_blocks_in_range()`：从右向左扫描已被跳过的逻辑区间 `[first_block, last_block)`，遇到已置为 `null_block` 的位置立刻 `break`（避免重复扫描），把刚离开窗口的块原地替换为 `null_block` 并立刻还给 `BlockPool`：

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：_remove_blocks_in_range
# 源码范围：L613–L620（连续节选）
freed: list[KVCacheBlock] = []
for i in range(last_block - 1, first_block - 1, -1):
    if blocks[i] == self._null_block:
        break
    freed.append(blocks[i])
    blocks[i] = self._null_block
if freed:
    self.block_pool.free_blocks(freed)
```

**跨组复用必须清零（`needs_kv_cache_zeroing`）**：在统一 `BlockPool` 下，一个刚被 Mamba 组或不同量化精度组释放的物理块，下一轮可能被借给普通 Attention 组（反之亦然）。如果残留字节被不同 dtype 或尚未完全写入的 Mamba 状态直接读取，可能解码出 `NaN`/`Inf`（`kv_cache_interface.py` L1014–L1022）。因此只要 `has_mamba_layers or has_mixed_precision_kv_cache` 为真，相关 Manager 就会开启 `_record_new_block_ids = True`（`single_type_kv_cache_manager.py` L86–L92），把本步新借出的块 ID 交给 Worker 在前向计算前统一清零。

### 3.4 部分块命中与 CoW 私有化重定向（`_apply_cow`）

当页大小统一放大了某组（如 FullAttention + Mamba `align`）的 `block_size`，使得 `hash_block_size < block_size` 时，前缀命中可能停在**一个物理大块的中间**（例如 `block_size=64`、`hash_block_size=16`，命中了第 32 个 token）。

由于该共享大块可能正被其他请求引用或登记在前缀缓存里，绝不能把本请求后续的新 token 直接追加写进这块共享块的后半段。vLLM V1 的处理方式是 **Copy-on-Write（写时复制）**：
1. 预检阶段（`get_num_blocks_to_allocate`）检测到 `_has_partial_local_hit` 后额外多预留 1 个空闲块；
2. 分配阶段（`allocate_new_blocks`）从块池借出 1 个私有 `cow_block`，调用 `_apply_cow()` 原地替换 `req_blocks[block_idx]`，并把 `(source_block, cow_block)` 记入 `_pending_cow_copies` 交由 Worker 在前向之前拷贝已命中前缀数据；
3. **双端引用锁定**：`source_block` 保留原本的命中引用、`cow_block` 额外多加一次 `ref_cnt += 1`，确保同一步内即使发生提前释放也不会在拷贝完成前回收两端块。

```python
# 文件：vllm/v1/core/single_type_kv_cache_manager.py
# 类：SingleTypeKVCacheManager
# 函数：_apply_cow
# 源码范围：L419–L425（连续节选）
req_blocks = self.req_to_blocks[request_id]
assert block_idx < len(req_blocks)
assert req_blocks[block_idx] is source_block
assert not source_block.is_null and source_block.ref_cnt > 0
req_blocks[block_idx] = cow_block
self._pending_cow_copies.append((source_block, cow_block))
cow_block.ref_cnt += 1
```

## 4. 避坑点与混合对齐推演

假设一个混合模型包含 1 组 Full Attention（原始 `block_size=16`、单层每块 32 KiB）和 1 组 SWA（`sliding_window=64`、原始 `block_size=16`、单层每块 64 KiB）：

```text
【启动期页统一】
max_page_size = 64 KiB → Full Attention 放大 block_size = 16 × (64/32) = 32（两组页大小均为 64 KiB，共用 BlockPool）
scheduler_block_size = 32（两组的公倍数对齐粒度），hash_block_size = 16

【运行期前缀对齐（Prompt 长度 128，max_cache_hit_length = 127）】
1. Full Attention 查表：命中前 3 块（3 × 32 = 96 token）
2. SWA 从右向左在 [0, 96) 内查连续窗口块：假设第 5 块（80~96）已淘汰，只在 [0, 64) 命中最后 4 块（[0, 16, 32, 48]）
   → 候选长度收缩为 64 token
3. 简单混合（is_simple_hybrid=True）1 轮收敛：Full Attention 将命中列表切片截断为前 2 块（64 token）
最终共同命中长度 = 64 token（FullAttention 持有 2 块，SWA 持有 4 块）
```

**容易误解的点：**
- **SWA / Mamba 的逻辑块表长度 ≠ 实际占用的物理块数**：两者在逻辑上仍按整条序列位置索引 `req_to_blocks`，但已滑出窗口或过期的历史位置被替换为 `null_block`（不消耗物理池容量），因此 `len(req_blocks)` 随序列增长，真实占用的物理块数却有常数上界。
- **`HybridKVCacheCoordinator` 对齐并不要求各组物理块数相等**：它对齐的是**token 维度上的命中长度 `hit_length`**；各组按自己的 `block_size` 换算块数（上例 64 token 在 FullAttention 占 2 块，在 SWA 占 4 块）。
- **并不是所有混合模型都需要清空新块**：只有 `has_mamba_layers` 或 `has_mixed_precision_kv_cache` 时 `needs_kv_cache_zeroing` 才为 `True`；同精度 Full + SWA 混合仍保持零清零开销。

## 5. 性能视角与自测

- **统一页大小 + 共享 `BlockPool` 彻底消除跨层显存孤岛**：在 Attention + SWA / Mamba 混合模型中，长文本阶段 SWA 与 Mamba 占块封顶，释放出的物理页可以直接被 Full Attention 层拿去承接更长上下文，把全局显存利用率推到接近 100%。
- **SWA 右向左匹配 + `null_block` 占位将前缀查找与运行占用同时降到窗口级**：即便一条 32K Prompt 开头早已淘汰，只要结尾最后 $W$ 个 token 仍在缓存里，SWA 层依然可以完整命中，无需重算前面的任何历史块。
- **CoW 重定向在保持块表 append-only 的同时挽回细粒度前缀命中**：页统一放大 `block_size`（例如到 64 或 128）后，如果强制按大块整块对齐会损失大量前缀命中率；局部尾块 CoW 用极小的单块拷贝代价换取细粒度命中收益。

**自测思考：**
1. 为什么 `unify_kv_cache_spec_page_size()` 优先通过“放大较小层的 `block_size`”来统一页大小，而不是直接把所有层都 `page_size_padded` 到最大值？Mamba 层为什么不能靠放大 `block_size`？
2. 在 `HybridKVCacheCoordinator.find_longest_cache_hit()` 的不动点循环中，为什么 `FullAttentionSpec` 只需查一次块池、后续直接截断，而 `SlidingWindowManager` 不能这么做？
3. 为什么混合精度 KV Cache 或含 Mamba 层的模型共用 `BlockPool` 时，新借出的物理块需要做清零（`needs_kv_cache_zeroing`），而普通单精度 `FullAttention` 模型不需要？

> [!note]- 参考答案
>
> 1. **放大 `block_size` 零显存浪费，padding 会直接白白浪费物理显存**：对普通注意力层，每块字节数与 `block_size` 成正比，把 `block_size` 乘以倍数后每一字节都用于存真实 K/V token；而 padding 出来的尾部字节永远不可用。但 `MambaSpec` 的单页存的是固定维度的循环状态（`conv_state` + `ssm_state`），其字节大小与 `block_size` 无关，放大 `block_size` 并不会改变页大小，因此只能通过 `page_size_padded` 补齐。
>
> 2. **FullAttention 具有向下封闭性，SWA 不具有**：FullAttention 要求从第 0 块到第 $k$ 块连续全部命中，因此只要命中了长度 $L$，任何更短的对齐长度 $L' < L$ 的所有块必然已经在刚才的命中列表里，直接切片截断即可。而 SWA 只需窗口末尾连续若干块命中（窗口之前可以是未命中的 `null_block`），当目标长度从 $L$ 缩小到 $L'$ 时，原来落在窗口之前的块现在进入了新窗口，必须重新去块池查这些块是否还在缓存中。
>
> 3. **防止跨组复用的旧字节被误解释为 NaN/Inf 或污染未写满的状态**：在普通单精度 `FullAttention` 中，每个新写入的 token 槽位都会先由当前前向完整覆写再被后续注意力读取，旧垃圾字节永远不会被读到。但 Mamba 层的状态块在部分路径下会被“先读后写”，而混合精度缓存中一个块从高精度/另一种格式回收后，其旧比特位在另一种 dtype 下可能直接构成 `NaN`/`Inf`，因此必须先由 Worker 清零。

[章节目录](../README.md) · [上一篇：释放与块账本](05-Release-and-Block-Ledger.md) · [下一章：Model and Weight Loading](../../05-Model-and-Weight-Loading/README.md)
