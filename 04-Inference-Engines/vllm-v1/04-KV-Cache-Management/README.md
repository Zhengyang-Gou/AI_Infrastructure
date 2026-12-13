# 04 · KV Cache Management

**本章回答：KV 块怎样定容量、借还引用、增量分配、前缀复用与安全回收？**

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | 各层 `KVCacheSpec`、可用缓存字节预算；请求的 token 范围、已有块与申请/释放指令 |
| 输出 | `KVCacheConfig`；前缀命中长度与块引用；新增块 ID、分配成功/失败与资源交还结果 |
| 本章负责 | 规格/分组与容量公式、块池与双向空闲队列、引用计数、请求块账本与增量分配、链式前缀哈希与淘汰、安全回收契约 |
| 唯一终点 | 止于交出 `KVCacheConfig`、块引用或块 ID；不决定调度/抢占策略，不创建实际 GPU KV 张量 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 选择谁执行、谁被抢占，重置 `Request` 进度与核心判停 | [03 · Scheduler](../03-Scheduler/README.md) |
| 探测可用显存、按 `KVCacheConfig` 分配并绑定 GPU KV 张量 | [05 · Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) |
| 组装 `BlockTable`、`slot_mapping` 与执行输入 | [06 · Model Execution](../06-Model-Execution/README.md) |
| Attention 算子与 PagedAttention 原理 | [03 · Attention Kernels](../../../03-Kernels-and-Optimization/01-attention-kernels/README.md) |

## 2. 篇目与行文结构

先读 [Overview](Overview.md) 建立容量规划与运行期块管理的全局图景，再按 01 → 05 走完单组 `FullAttention` 固定主线，最后选读 06 进阶篇掌握混合架构与特种缓存。每篇 Core-Modules 统一按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，跨章边界仅在本页与各篇开头交代一次。

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [规格、分组与容量](Core-Modules/01-Spec-Groups-and-Capacity.md) | `Spec → Group → Config`、page 字节成本与块池容量上限 |
| 02 | [块池与引用计数](Core-Modules/02-Block-Pool-and-References.md) | `KVCacheBlock` 元数据、侵入式双向空闲队列、`touch` 与按 hash 分流归还 |
| 03 | [请求块与增量分配](Core-Modules/03-Allocation-and-Request-Blocks.md) | `req_to_blocks` 账本、evictable 命中块扣减预测与增量新块追加 |
| 04 | [前缀缓存与淘汰](Core-Modules/04-Prefix-Cache-and-Eviction.md) | 链式父哈希、`num_tokens - 1` 边界、零拷贝复用与身份淘汰 |
| 05 | [释放与块账本](Core-Modules/05-Release-and-Block-Ledger.md) | 逆序释放、延迟交还安全契约、滑窗在途保护与案例 B |
| 06 | [混合架构与特种缓存（进阶）](Core-Modules/06-Hybrid-and-Special-KV-Caches.md) | 页大小统一、`HybridKVCacheCoordinator` 前缀对齐、SWA/MLA/Mamba 与部分块 CoW |

## 3. 案例 B：块账本

完整条件、三轮块数表与释放后状态只在 [Core 05 §4](Core-Modules/05-Release-and-Block-Ledger.md#4-避坑点与案例-b完整的块账本) 唯一维护，各轮计算位置由外部给定。

## 4. 验收

固定主线沿单卡、单个 `FullAttention` 分组，无量化与跨层共享（见 [总目录 §1](../README.md#1-固定运行配置)）。读完本章应能回答：

- 为什么 32 层模型在单个 `FullAttention` 分组下只需维护一套逻辑块表，并能从字节预算手算原始块数与可用块数。
- 为什么 `FreeKVCacheBlockQueue` 要用侵入式双向链表而不是 Python `list`，以及释放块为何按有无 `hash` 分别挂到队首和队尾。
- 为什么命中一个 `ref_cnt=0` 的前缀块依然会消耗当前可用空闲块数。
- 为什么 Prefix Cache 必须使用父块链式哈希，且 Prompt 恰好落在块边界时仍要重算最后一块。
- 为什么请求结束时要区分 `pop_blocks_for_free()` 与 `free_blocks()`，以及为什么逆序归还尾块有利于前缀复用。
- （进阶 06）混合模型如何通过页大小统一共用同一个 `BlockPool`，以及 `HybridKVCacheCoordinator`、SWA 滑窗回收与部分块 CoW 重定向如何协同。

[源码纵览](../00-Overview.md) · [上一章：Scheduler](../03-Scheduler/README.md) · [下一章：Model and Weight Loading](../05-Model-and-Weight-Loading/README.md)
