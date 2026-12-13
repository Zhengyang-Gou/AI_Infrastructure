---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# KV Cache Management Overview

**KV Cache Management 是 vLLM V1 的显存分页账本与前缀复用引擎。** 它在启动期把 GPU 可用字节预算折算成静态的 `KVCacheConfig`，在运行期以纯 CPU 元数据完成 $O(1)$ 的块借还、引用计数与零拷贝前缀共享，彻底消除运行期 GPU 显存动态分配与碎片。

## 1. 两条主线与组件分工

```text
【启动期：容量规划】
各层 KVCacheSpec + 可用字节预算 → 按兼容规格分组 → 计算块数与各层存储需求 → KVCacheConfig

【运行期：纯 CPU 元数据块管理】
KVCacheManager（面向请求的查询 / 分配 / 释放接口）
└─ KVCacheCoordinator（单组为 UnitaryKVCacheCoordinator；混合多组为 HybridKVCacheCoordinator）
   ├─ SingleTypeKVCacheManager（维护每组 req_to_blocks 请求账本）
   │  └─ FullAttentionManager / SlidingWindowManager / MambaManager（各类型匹配与回收规则）
   └─ BlockPool（共享块池：KVCacheBlock 元数据、侵入式双向空闲队列、hash 索引）
```

| 核心对象 | 职责与特征 |
| --- | --- |
| `KVCacheSpec` / `KVCacheGroupSpec` | 单层 KV 规格（`block_size`、`num_kv_heads`、`head_size`、`dtype`）及共用一套逻辑块表的层分组 |
| `KVCacheConfig` | 启动期容量规划结果：池中 `num_blocks`、各层 `KVCacheTensor` 字节描述与分组信息 |
| `KVCacheBlock` | 纯 CPU 元数据（`block_id`、`ref_cnt`、`block_hash`、`prev/next_free_block`、`is_null`），不含 GPU 张量 |
| `req_to_blocks` | 单条请求在一个缓存分组中持有的有序物理块引用列表 |
| `KVCacheBlocks` | 按分组包装的块引用视图，供上游提取物理 `block_id` |

## 2. 对外接口契约

| 接口 | 输入 | 输出 / 效果 |
| --- | --- | --- |
| `get_computed_blocks` | 请求 token 历史与链式哈希 | 命中的分组块引用、命中 token 数与 `shared_prefix_boundary`（只查不增引用） |
| `allocate_slots` | 请求、本次新计算量、命中块与命中长度 | 接入命中块并借出新增块，返回**新增块**；容量不足返回 `None` |
| `get_blocks` / `get_block_ids` | `request_id` | 请求当前持有的完整块集合或物理块 ID |
| `free` | 已确认可安全归还的请求 | 移出请求块账本并逆序交还引用 |
| `pop_blocks_for_free` | 请求 | 仅移出块账本并交出仍带引用的块，供调用者等在途 GPU/传输结束后再归还 |

## 3. 必须分清的四组概念

- **请求释放 vs 缓存淘汰**：释放仅让 `ref_cnt` 减 1（归零后挂入空闲队列，物理数据与 `hash` 仍可继续命中）；淘汰则是在块被借作新内容或显式失效时摘除其前缀哈希身份。
- **查询命中 vs 占用容量**：`get_computed_blocks` 只查索引不锁块；真正接入 `allocate_slots` 时，若命中块原本 `ref_cnt == 0`（在空闲队列中），将其 `touch` 移出空闲队列同样会消耗可用空闲块数。
- **逻辑位置 vs 物理块 ID**：请求的第几个逻辑块由 `req_to_blocks` 的下标表达，物理槽位由 `block_id` 指定；一个分组下的所有层共用同一份逻辑到物理的块 ID 映射，无需把层数乘进块表长度。
- **hash 登记 vs GPU 写入完成**：`allocate_slots` 在执行下发前即登记前缀哈希，安全复用依赖调用方保证在途执行与释放顺序，不能仅凭哈希存在断定 GPU 写入已结算。

## 4. KV 缓存管理的核心性能取舍

1. **为什么把容量规划与运行期块借还全部做成纯 CPU 账本**：GPU 大张量在启动期一次 `torch.zeros` 静态分配完毕，运行期所有分页分配、前缀共享与淘汰都在 CPU 侧操作轻量的 `KVCacheBlock` 对象，彻底规避 `cudaMalloc`/显存碎片与大张量拷贝开销。
2. **为什么用侵入式双向链表 + 按 hash 分流空闲队列**：前缀命中 `touch()` 需要 $O(1)$ 从空闲队列中间摘除指定块；释放时将无 hash 的尾块插队首优先复用、带 hash 的完整前缀块插队尾延后淘汰，天然构成零额外成本的 LRU 缓存保护策略。
3. **为什么前缀缓存按块级链式哈希实现零拷贝共享**：相同系统提示词与多轮对话前缀只需让多个请求共同 `touch()` 同一批物理块（`ref_cnt > 1`），既直接省去大段 Prefill 算力，又将多并发共享前缀的显存占用压到 1 份。

## 5. 阅读路线

按顺序深入：[01 规格与容量](Core-Modules/01-Spec-Groups-and-Capacity.md) → [02 块池与引用计数](Core-Modules/02-Block-Pool-and-References.md) → [03 请求块与增量分配](Core-Modules/03-Allocation-and-Request-Blocks.md) → [04 前缀缓存与淘汰](Core-Modules/04-Prefix-Cache-and-Eviction.md) → [05 释放与块账本](Core-Modules/05-Release-and-Block-Ledger.md)（完整案例 B 在 Core 05）→ [06 混合架构与特种缓存（进阶）](Core-Modules/06-Hybrid-and-Special-KV-Caches.md)。

[返回章节目录](README.md) · [开始阅读 Core 01](Core-Modules/01-Spec-Groups-and-Capacity.md)
