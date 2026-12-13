# 02 · GPU 硬件、拓扑与运行时

按 **硬件层（通用 GPU 架构 → Hopper/Blackwell 与单机拓扑）→ 软件运行时层（CUDA 异步与 Graph → PyTorch 显存与编译）** 自底向上构建单机性能心智模型。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · GPU 硬件架构](01-gpu-architecture/README.md) | 整卡硬件组成与宏观架构、SM 4 分区微架构与 Tensor Core/SFU、合并访存/`LDG.128`/Bank Conflict/`cp.async`、ITS/Warp Shuffle、Occupancy/Wave Quantization/Stalls | 5 篇 |
| [02 · Hopper / Blackwell 与单机拓扑](02-hopper-blackwell-and-topology/README.md) | Hopper/Blackwell（TMA/WGMMA/TMEM/FP8-FP4）、NVLink/NVSwitch/PCIe/NUMA 单机多卡拓扑 | 待补充（占位） |
| [03 · CUDA 异步与 Graph](03-cuda-execution/README.md) | Host 命令队列与 Stream/Event 重叠、CUDA Graph 限制、vLLM V1 Piecewise CUDA Graph | 3 篇 |
| [04 · PyTorch 运行时](04-pytorch-runtime/README.md) | Caching Allocator 分池碎片与 `profile_run`、`torch.compile`（Dynamo/Guard/Graph Break/Inductor） | 2 篇 |

---

[上一节：01 · 大模型推理机理](../01-llm-basics/README.md) · [返回 02 · LLM & Hardware](../README.md) · [下一模块：03 · Kernels & Optimization](../../03-Kernels-and-Optimization/README.md)
