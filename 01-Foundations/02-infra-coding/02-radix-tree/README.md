# 02 · 基数树（Radix Tree）

拆解 SGLang `RadixAttention` 的核心数据结构：先掌握插入、分裂与最长前缀匹配，再掌握引用计数保护与自底向上淘汰。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [插入、节点分裂与最长前缀匹配](01-Insert-Split-and-Match.md) | 压缩前缀边、部分匹配分裂节点、任意粒度前缀复用 |
| 02 | [引用计数加锁与自底向上淘汰](02-RefCount-and-Eviction.md) | `lock_ref` 沿路径加减、叶子节点最小堆 LRU 驱逐 |

---

[上一专题：01 · 缓存淘汰](../01-cache/README.md) · [返回 02 · Infra 高频手撕](../README.md) · [下一专题：03 · 调度队列与环形缓冲](../03-queues-and-schedulers/README.md)
