# 01 · GPU 硬件架构

不写汇编，但把推理引擎优化和面试高频追问的 GPU 硬件层级、访存机制与调度权衡彻底吃透。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [SM、Warp 与存储带宽层级](01-SM-Warp-and-Memory-Hierarchy.md) | SM、Warp(32线程)、HBM vs SRAM、Tensor Core、PCIe vs NVLink |
| 02 | [合并访存与 Shared Memory Bank Conflict](02-Coalescing-and-BankConflict.md) | HBM 合并访存、32-Bank 冲突 32×32 网格例子与 Padding/Swizzle 解法 |
| 03 | [Warp Divergence 与 Occupancy 权衡](03-Warp-Divergence-and-Occupancy.md) | SIMT 分支分化、寄存器/SRAM 制约 Occupancy 与为什么 100% 不一定最快 |

---

[返回 02 · GPU 硬件与运行时](../README.md) · [下一专题：02 · CUDA 异步与 Graph](../02-cuda-execution/README.md)
