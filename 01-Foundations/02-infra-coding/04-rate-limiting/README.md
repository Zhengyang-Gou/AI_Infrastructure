# 04 · 限流算法

区分允许受控突发的**令牌桶**与强制匀速流出的**漏桶**，分别对应推理 API 网关限流与网络发送端 Pacing。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [令牌桶限流（Token Bucket）](01-Token-Bucket.md) | 惰性补充 O(1) 实现、`steady_clock`、按 token 权重扣减与允许突发 |
| 02 | [漏桶限流（Leaky Bucket）](02-Leaky-Bucket.md) | 强制恒定流出速率、虚拟排空时间 O(1) 实现与网络 Pacing |

---

[上一专题：03 · 调度队列与环形缓冲](../03-queues-and-schedulers/README.md) · [返回 02 · Infra 高频手撕](../README.md) · [下一专题：05 · 内存池与对象池](../05-memory-pool/README.md)
