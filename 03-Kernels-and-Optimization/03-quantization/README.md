# 03 · 低精度量化常识

先吃透量化的数学映射、分组粒度与离群值治理，再站在系统工程师视角算清 **W4A16、FP8 权重/激活、FP8 KV Cache** 在 Prefill 和 Decode 阶段分别救什么瓶颈。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 00 | [量化基础：数学映射、分组粒度与离群值治理](00-Quantization-Fundamentals.md) | 线性量化公式、对称/非对称、Per-Group 粒度、激活离群值（AWQ/SmoothQuant）与 FP8 `E4M3`/`E5M2` |
| 01 | [权重量化：W4A16 与 FP8](01-Weight-Quant-W4A16-and-FP8.md) | 为什么 W4A16 救 Decode 访存、FP8 Tensor Core 救 Prefill 算力 |
| 02 | [FP8 KV Cache 收益与权衡](02-FP8-KV-Cache-Math.md) | 显存减半翻倍并发、长上下文 Attention 带宽收益与 Per-Tensor/Per-Head Scale |

---

[上一专题：02 · 轻量 Triton 实践](../02-triton-basics/README.md) · [返回 03 · Kernels & Optimization](../README.md) · [下一专题：04 · 投机采样与 MTP](../04-speculative-decoding/README.md)
