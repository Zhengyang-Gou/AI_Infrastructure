# 01 · 核心推理概念

打牢一次自回归生成请求的完整执行逻辑：输入怎么变成张量、KV 怎么缓存、两阶段为什么瓶颈相反、采样怎么执行。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [Transformer 架构与推理张量流](01-Transformer-Architecture.md) | Decoder-only Block 结构、Prefill 与 Decode 张量维度变化 |
| 02 | [Attention 机制与 MHA / GQA / MQA](02-Attention-Mechanism.md) | 缩放点积注意力、Causal Mask 与共享 KV Head 压缩 |
| 03 | [Prefill 与 Decode 两阶段](03-Prefill-and-Decode.md) | 计算受限 vs 访存受限、两阶段混跑冲突与切块/分离思路 |
| 04 | [KV Cache 原理与生命周期](04-KV-Cache-Principles.md) | 只存 K/V 不存 Q、分配回收流程、连续预留碎片与分页动机 |
| 05 | [Sampling 采样策略与执行链路](05-Sampling-Strategies.md) | vLLM V1 采样流水线顺序、Temperature/Top-k/Top-p/Min-p 与性能开销 |
| 06 | [端到端推理链路与核心指标](06-LLM-Inference-Metrics.md) | 请求链路映射到 TTFT / TPOT / ITL / Goodput / MFU |

---

[返回 01 · 大模型推理机理](../README.md) · [下一专题：02 · 现代进阶架构](../02-advanced-architectures/README.md)
