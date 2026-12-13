# 02 · Hopper / Blackwell 架构与单机拓扑（待补充）

> 占位目录：紧接 [01 · GPU 硬件架构](../01-gpu-architecture/README.md)，聚焦新一代 GPU 硬件特化演进与单机多卡互联拓扑，补齐算子流水线与多卡通信的硬件前置。

## 规划方向

- NVIDIA Hopper / Blackwell 核心特性：WGMMA、TMA（Tensor Memory Accelerator）异步拷贝、Thread Block Cluster / DSM、Blackwell TMEM 与 FP8/FP4 原生硬件支持
- 单机多卡互联拓扑：NVLink / NVSwitch（含 GB200 NVL72）、PCIe Switch、NUMA 节点映射与 `nvidia-smi topo -m` 拓扑避坑（避免跨 NUMA/PCIe 降级）

---

[上一专题：01 · GPU 硬件架构](../01-gpu-architecture/README.md) · [返回 02 · GPU 硬件与运行时](../README.md) · [下一专题：03 · CUDA 异步与 Graph](../03-cuda-execution/README.md)
