# 03 · Roofline 与手算性能模型

面试必考核心硬功：脱离资料手算大模型显存占用、KV Cache 体积、Prefill/Decode FLOPs 与算术强度，用 Roofline 模型定量定位系统瓶颈。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [显存占用与 KV Cache 体积手算](01-Memory-and-KV-Cache-Math.md) | 权重显存、MHA/GQA/MLA 的 KV 公式与最大并发估算 |
| 02 | [FLOPs、算术强度与 Roofline 模型](02-FLOPs-and-Roofline-Model.md) | 证明 Prefill（计算受限）vs Decode（访存受限）与 Batch 拐点推导 |

---

[上一专题：02 · 现代进阶架构](../02-advanced-architectures/README.md) · [返回 01 · 大模型推理机理](../README.md)
