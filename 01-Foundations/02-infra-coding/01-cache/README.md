# 01 · 缓存淘汰（LRU / LFU）

掌握 O(1) 缓存淘汰结构及其高并发分片锁改造，直接衔接推理引擎 Prefix Cache 驱逐。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [LRU 缓存](01-LRU-Cache.md) | 哈希表 + 双向链表 O(1) 实现、`std::list::splice`、分片锁并发改造 |
| 02 | [LFU 缓存](02-LFU-Cache.md) | 双哈希表 + `min_freq` 桶设计、抗大扫描缓存污染 |

---

[返回 02 · Infra 高频手撕](../README.md) · [下一专题：02 · 基数树](../02-radix-tree/README.md)
