# 02 · 现代进阶架构（RoPE、MLA & MoE）

在 MHA/GQA 基础之上，补齐当前工业界推理架构绕不开的三大核心演进：**RoPE**、DeepSeek **MLA** 与 **MoE 稀疏激活**。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [RoPE 旋转位置编码与推理工程细节](01-RoPE.md) | 2D 旋转相对位置性质、YaRN/NTK 外推、KV 位置编码与 Prefix Cache 对齐坑 |
| 02 | [MLA 与双矩阵吸收](02-MLA.md) | 低秩压缩 KV（1/57）、$W^{UK}/W^{UV}$ 双矩阵吸收、解耦 RoPE 与 Prefill/Decode 双路径 |
| 03 | [MoE 稀疏激活与路由](03-MoE-Routing-and-Sparsity.md) | 总参数 vs 激活参数、门控路由与单卡/多卡显存带宽特征 |

---

[上一专题：01 · 核心推理概念](../01-core-concepts/README.md) · [返回 01 · 大模型推理机理](../README.md) · [下一专题：03 · Roofline 与手算公式](../03-roofline-and-math/README.md)
