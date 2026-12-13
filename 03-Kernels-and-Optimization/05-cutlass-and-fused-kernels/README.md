# 05 · CUTLASS、FlashInfer 与自定义融合算子（待补充）

> 占位目录：承接 Attention 算子与 Triton 基础，深入工业级算子库与自定义算子融合实现。

## 规划方向

- FlashAttention v3 与 TMA / Warp Specialization 异步流水线
- FlashInfer 与 MLA / GQA 融合算子实现原理
- CUTLASS / CuTe 分块抽象与 GEMM 调优核心概念
- 自定义融合算子实战（如 `RMSNorm + RoPE + Quant` 融合）

---

[上一节：04 · 投机采样与 MTP](../04-speculative-decoding/README.md) · [返回 03 · Kernels & Optimization](../README.md) · [下一节：06 · 图编译进阶](../06-graph-compilation/README.md)
