# 01 · GPU 硬件架构

按「**先见整卡全貌 → 再进单个 SM → 访存与异步流水线 → Warp 通信 → 芯片级调度与 Stall 诊断**」自顶向下展开，彻底打通大模型推理与算子调优背后的硬件原理。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 00 | [GPU 整卡硬件组成与宏观架构](00-GPU-Hardware-Composition.md) | CPU vs GPU 硅片取舍、板卡封装（Die + HBM + NVLink/PCIe）、GigaThread / GPC-TPC-SM / L2 / Copy Engine 与软硬件映射 |
| 01 | [SM 微架构、Tensor Core 与存储层级](01-SM-Microarchitecture-and-Tensor-Core.md) | SM 4 个 Sub-partition、CUDA Core / Tensor Core（Warp 级 MMA）/ SFU 算力鸿沟、Register / L1-SMEM / Local Memory / L2 / HBM 金字塔 |
| 02 | [合并访存、Bank Conflict 与异步流水线](02-Memory-Access-and-Async-Pipeline.md) | HBM 合并访存与 `LDG.128` 向量化、32-Bank 冲突（Padding vs Swizzle）、`cp.async` 与 Triton `num_stages`、L2 Block Swizzling |
| 03 | [Warp 执行模型与片内通信原语](03-Warp-Execution-and-Communication.md) | Volta+ ITS 独立线程调度、Warp Divergence、Warp Shuffle 蝶形归约 + 两级 Block 归约、跨 Block 同步死锁红线 |
| 04 | [Occupancy、Wave Quantization 与 Warp Stalls](04-Occupancy-Wave-Quantization-and-Stalls.md) | SM 四维资源木桶、Register Spilling 与 Tiling 权衡、Wave Quantization 波次尾效应、`ncu` Warp Stall 瓶颈诊断 |

---

[返回 02 · GPU 硬件与运行时](../README.md) · [下一专题：02 · Hopper / Blackwell 与单机拓扑](../02-hopper-blackwell-and-topology/README.md)
