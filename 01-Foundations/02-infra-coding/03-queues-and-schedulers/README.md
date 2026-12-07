# 03 · 调度队列与环形缓冲

覆盖推理服务里最常用的三种队列/调度器：有界阻塞队列、无锁 SPSC Ring Buffer、防饥饿优先级调度器。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [MPMC 有界阻塞队列](01-Bounded-Blocking-Queue.md) | `mutex + 双 cv` 反压控制与优雅关闭 `close()` |
| 02 | [无锁 SPSC 环形缓冲区](02-LockFree-SPSC-RingBuffer.md) | 2 的幂容量、单调原子头尾指针、`acquire/release` 与防伪共享 |
| 03 | [防饥饿优先级调度器](03-Priority-Scheduler.md) | 自定义比较器堆 + Aging 老化机制防低优请求饿死 |

---

[上一专题：02 · 基数树](../02-radix-tree/README.md) · [返回 02 · Infra 高频手撕](../README.md) · [下一专题：04 · 限流算法](../04-rate-limiting/README.md)
