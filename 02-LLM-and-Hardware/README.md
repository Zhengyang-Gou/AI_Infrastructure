# 02 · LLM & Hardware（大模型推理机理与硬件底座）

本模块构建单机与硬件层的核心心智模型：从 Transformer / GQA / RoPE / MLA / MoE 机理与 **Roofline 算术强度建模** 出发，下沉到 GPU 硬件执行模型、Hopper/Blackwell 架构与单机多卡拓扑（NVLink / PCIe / NUMA），以及 CUDA Stream/Graph 与 PyTorch 运行时。

## 目录索引

| 子模块 | 细分专题 | 掌握深度 |
| :--- | :--- | :--- |
| [01 · 大模型推理机理](01-llm-basics/README.md) | `01-core-concepts`、`02-advanced-architectures`、`03-roofline-and-math`（12 篇） | 【手写/熟练】 |
| [02 · GPU 硬件、拓扑与运行时](02-gpu-and-runtime/README.md) | `01-gpu-architecture`、`02-hopper-blackwell-and-topology`（占位）、`03-cuda-execution`、`04-pytorch-runtime`（10 篇） | 【原理/实操】 |

---

[上一模块：01 · Foundations](../01-Foundations/README.md) · [下一模块：03 · Kernels & Optimization](../03-Kernels-and-Optimization/README.md) · [项目架构文档](../ai_infra.md)
