# 03 · CUDA 异步与 Graph

理解 CPU 如何异步驱动 GPU 避免气泡，以及标准 CUDA Graph 与 vLLM V1 Piecewise CUDA Graph 的核心差异。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [CUDA Stream、Event 与重叠执行](01-CUDA-Stream-Event-and-Overlap.md) | CPU 异步下发、多 Stream 并发、H2D/NCCL 与计算 Overlap |
| 02 | [CUDA Graph 原理与使用限制](02-CUDA-Graph.md) | Decode CPU Launch Bound 账本、Capture/Replay 原理与固定地址/形状限制 |
| 03 | [vLLM V1 的 Piecewise CUDA Graph](03-Piecewise-CUDA-Graph.md) | 按 Attention 切图兼顾 Chunked Prefill、与 Full Graph 的混合派发 |

---

[上一专题：02 · Hopper / Blackwell 与单机拓扑](../02-hopper-blackwell-and-topology/README.md) · [返回 02 · GPU 硬件与运行时](../README.md) · [下一专题：04 · PyTorch 运行时](../04-pytorch-runtime/README.md)
