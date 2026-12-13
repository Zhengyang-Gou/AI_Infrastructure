# 03 · Kernels & Optimization（底层算子、图编译与算法优化）

本模块聚焦单机算子级与算法级推理加速：吃透 Online Softmax、FlashAttention / PagedAttention / FlashDecoding 等 IO-Aware 注意力算子、Triton / CUTLASS / FlashInfer 与自定义融合算子、图编译进阶，以及低比特量化（INT8 / FP8 / FP4 / AWQ / GPTQ）与投机采样 / MTP。

## 目录索引

| 子模块 | 核心聚焦 | 状态 |
| :--- | :--- | :--- |
| [01 · Attention 算子](01-attention-kernels/README.md) | Online Softmax、FlashAttention（v1/v2/v3）、PagedAttention、FlashDecoding（Split-KV） | 4 篇 |
| [02 · 轻量 Triton 实践](02-triton-basics/README.md) | Triton Block 编程模型、Fused Softmax / RMSNorm 带宽对比思路 | 2 篇 |
| [03 · 低精度量化](03-quantization/README.md) | 量化数学与离群值治理（AWQ/SmoothQuant/FP8）、W4A16 救 Decode vs FP8 提 Prefill、FP8 KV Cache 收益手算 | 3 篇 |
| [04 · 投机采样与 MTP](04-speculative-decoding/README.md) | Speculative Decoding 无损证明、KV 回滚、N-gram / EAGLE / DeepSeek MTP | 2 篇 |
| [05 · CUTLASS、FlashInfer 与融合算子](05-cutlass-and-fused-kernels/README.md) | CUTLASS / CuTe、FlashInfer、MLA/GQA 融合、`RMSNorm + RoPE + Quant`、TMA 流水线 | 待补充（占位） |
| [06 · 图编译进阶](06-graph-compilation/README.md) | `torch.compile` / TorchInductor 推理图优化、CUDA Graph 协同与编译期优化对比 | 待补充（占位） |

---

[上一模块：02 · LLM & Hardware](../02-LLM-and-Hardware/README.md) · [下一模块：04 · Inference Engines](../04-Inference-Engines/README.md) · [项目架构文档](../ai_infra.md)
