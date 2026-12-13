# 02 · 集合通信与 MoE 通信库（待补充）

> 占位目录：深入集合通信底层算法、MoE All-to-All 通信加速与计算通信流水线掩盖。

## 规划方向

- 集合通信原语与拓扑算法：AllReduce / AllGather / ReduceScatter / All-to-All（Ring / Tree / NVLS）
- NCCL / RCCL 架构、`nccl-tests` 带宽验证与常见卡死/降速排查
- MoE 通信优化：DeepEP、NVSHMEM 单边通信与 Dual-Batch Overlap（计算通信重叠）

---

[上一节：01 · 分布式并行范式](../01-parallelism/README.md) · [返回 05 · Distributed & PD Serving](../README.md) · [下一节：03 · RDMA 与智算网络](../03-rdma-and-ai-networking/README.md)
