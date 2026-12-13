# 02 · 现代进阶架构（RoPE、MLA、MoE & 混合/稀疏注意力）

在 MHA/GQA 基础之上，补齐当前工业界推理架构绕不开的四大核心演进：**RoPE**、DeepSeek **MLA**、**MoE 稀疏激活**，以及突破长上下文瓶颈的**混合线性/稀疏注意力**。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [RoPE 旋转位置编码与推理工程细节](01-RoPE.md) | 2D 旋转相对位置性质、YaRN/NTK 外推与 NoPE、Interleaved vs `rotate_half` 布局与 Prefix Cache 坑 |
| 02 | [MLA 与双矩阵吸收](02-MLA.md) | 低秩压缩 KV（1/57）、$W^{UK}/W^{UV}$ 双矩阵吸收、解耦 RoPE 与 Prefill/Decode 双路径 |
| 03 | [MoE 稀疏激活与路由](03-MoE-Routing-and-Sparsity.md) | 细粒度+共享专家、无辅助损失与 Node-limited 路由、Fused MoE（Permutation + Grouped GEMM）与小 Batch 访存瓶颈 |
| 04 | [混合架构与稀疏/线性注意力](04-Hybrid-Linear-and-Sparse-Attention.md) | SWA 交错、Mamba/Gated DeltaNet 混合架构、原生块级稀疏（NSA/DSA），以及 `KVCacheGroup` 与状态快照回滚难题 |

---

[上一专题：01 · 核心推理概念](../01-core-concepts/README.md) · [返回 01 · 大模型推理机理](../README.md) · [下一专题：03 · Roofline 与手算公式](../03-roofline-and-math/README.md)
