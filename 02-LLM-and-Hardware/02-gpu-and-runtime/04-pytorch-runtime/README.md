# 04 · PyTorch 运行时

理解 PyTorch 在底层怎么管显存和编译融合算子，衔接 vLLM V1 启动时的 `profile_run` 与 `torch.compile` 流水线。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [PyTorch Caching Allocator 与显存碎片](01-PyTorch-Caching-Allocator.md) | `allocated` vs `reserved`、显存碎片原因、`profile_run` 预占 KV 池原理 |
| 02 | [torch.compile 与算子融合](02-Torch-Compile-and-Fusion.md) | Dynamo 抓图 + Inductor 生成融合 Triton Kernel、减少 HBM 读写 |

---

[上一专题：03 · CUDA 异步与 Graph](../03-cuda-execution/README.md) · [返回 02 · GPU 硬件与运行时](../README.md) · [下一模块：03 · Kernels & Optimization](../../../03-Kernels-and-Optimization/README.md)
