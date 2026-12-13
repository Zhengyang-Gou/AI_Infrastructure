# 02 · 轻量 Triton 实践

不卷 CUTLASS/PTX，用最轻的成本理解 GPU Block 级编程与算子融合如何直接把有效显存带宽拉满。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [Triton 编程模型与访存抽象](01-Triton-Programming-Model.md) | Program ID、Block 级指针运算、`tl.load`/`tl.store` 与 Masking |
| 02 | [Fused Softmax 与 RMSNorm 实战思路](02-Fused-Softmax-and-RMSNorm.md) | 融合成 1 趟 HBM 读写、有效带宽公式与 PyTorch 原生对比 |

---

[上一专题：01 · Attention 算子](../01-attention-kernels/README.md) · [返回 03 · Kernels & Optimization](../README.md) · [下一专题：03 · 低精度量化常识](../03-quantization/README.md)
