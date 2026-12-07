# 02 · GPU 硬件与运行时

建立从 GPU 硬件执行模型、CUDA 异步与图捕获到 PyTorch 显存池和 `torch.compile` 的单机性能心智模型。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · GPU 硬件架构](01-gpu-architecture/README.md) | SM/Warp/HBM/SRAM/Tensor Core、合并访存、Bank Conflict、Warp Divergence 与 Occupancy | 3 篇 |
| [02 · CUDA 异步与 Graph](02-cuda-execution/README.md) | Stream/Event 重叠、CUDA Graph 限制、vLLM V1 Piecewise CUDA Graph | 3 篇 |
| [03 · PyTorch 运行时](03-pytorch-runtime/README.md) | Caching Allocator、显存碎片与 `profile_run`、`torch.compile` 融合 | 2 篇 |

---

[上一节：01 · 大模型推理机理](../01-llm-basics/README.md) · [返回 02 · LLM & GPU Systems](../README.md) · [下一节：03 · 算子、低精度与投机采样](../03-kernels-and-quant/README.md)
