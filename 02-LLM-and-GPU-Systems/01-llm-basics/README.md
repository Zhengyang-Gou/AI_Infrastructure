# 01 · 大模型推理机理

从 Transformer 基础推理张量流出发，延伸到现代 MLA/MoE 架构，最终落脚到 Roofline 与显存/FLOPs 手算模型。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · 核心推理概念](01-core-concepts/README.md) | Transformer 张量流、Attention/GQA、Prefill/Decode、KV Cache、Sampling、端到端指标 | 6 篇 |
| [02 · 现代进阶架构（RoPE、MLA & MoE）](02-advanced-architectures/README.md) | RoPE 旋转位置编码、DeepSeek MLA 双矩阵吸收、MoE 稀疏路由与访存特征 | 3 篇 |
| [03 · Roofline 与手算公式](03-roofline-and-math/README.md) | 手算权重与 KV 显存、Prefill/Decode FLOPs、算术强度与 Roofline 拐点 | 2 篇 |

---

[返回 02 · LLM & GPU Systems](../README.md) · [下一节：02 · GPU 硬件与运行时](../02-gpu-and-runtime/README.md)
