# 01 · Attention 算子

从 Online Softmax 与 FlashAttention 延伸到推理引擎特有的 PagedAttention 物理块寻址与长上下文 FlashDecoding。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 00 | [Online Softmax 与分块归约](00-Online-Softmax.md) | Safe Softmax、Block-wise Online Softmax 与 `(m, l, n)` 在线归约推导 |
| 01 | [FlashAttention 分块计算与 IO 优化](01-FlashAttention.md) | Tiling 片上 SRAM 驻留、HBM IO 复杂度分析与 FA1→FA2→FA3 演进 |
| 02 | [PagedAttention 内核访存与寻址](02-PagedAttention.md) | `slot_mapping` 写 KV、`block_table` 读 KV 与 `block_size` 选型权衡 |
| 03 | [FlashDecoding（长上下文 Split-KV 并行）](03-FlashDecoding.md) | 小 Batch 长上下文 SM 吃不饱问题、Split-KV 切分与两阶段 LSE 归约 |

---

[返回 03 · Kernels & Optimization](../README.md) · [下一专题：02 · 轻量 Triton 实践](../02-triton-basics/README.md)
