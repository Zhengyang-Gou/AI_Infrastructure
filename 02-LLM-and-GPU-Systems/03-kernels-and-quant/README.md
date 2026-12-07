# 03 · 算子、低精度与投机采样

定位为【原理/轻实操】（不卷手写 CUTLASS / PTX）：吃透 Attention 访存逻辑、轻量 Triton 融合算子、量化带宽收益手算与投机采样调度影响。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · Attention 算子](01-attention-kernels/README.md) | Online Softmax、FlashAttention、PagedAttention、FlashDecoding（Split-KV） | 4 篇 |
| [02 · 轻量 Triton 实践](02-triton-basics/README.md) | Triton Block 编程模型、Fused Softmax / RMSNorm 带宽对比思路 | 2 篇 |
| [03 · 低精度量化常识](03-quantization/README.md) | W4A16 救 Decode vs FP8 提 Prefill、FP8 KV Cache 收益手算 | 2 篇 |
| [04 · 投机采样与 MTP](04-speculative-decoding/README.md) | Speculative Decoding 无损证明、KV 回滚、N-gram / EAGLE / DeepSeek MTP | 2 篇 |

---

[上一节：02 · GPU 硬件与运行时](../02-gpu-and-runtime/README.md) · [返回 02 · LLM & GPU Systems](../README.md) · [下一节：04 · 性能剖析与压测](../04-profiling-and-benchmark/README.md)
