# 05 · 内存池与对象池

理解零碎片 O(1) 固定块内存池（FreeList）的实现，以及它如何演进为 C++ 对象池与 vLLM `BlockPool`。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [固定块内存池（FreeList）](01-Fixed-Block-FreeList.md) | 嵌入式空闲链表 O(1) 分配/释放、零外部碎片与线程安全 |
| 02 | [对象池与 vLLM BlockPool 对比](02-Object-Pool-and-BlockPool.md) | Placement New / 显式析构、CPU 元数据管 GPU 物理块的设计 |

---

[上一专题：04 · 限流算法](../04-rate-limiting/README.md) · [返回 02 · Infra 高频手撕](../README.md)
