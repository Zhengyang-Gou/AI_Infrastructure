# 02 · 虚拟内存、锁页与零拷贝

打通操作系统内存管理与 PagedAttention、CUDA 异步 H2D、RDMA 内存注册、GPUDirect RDMA 之间的底层因果链。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [虚拟内存、页表与 HugePage](01-Virtual-Memory-and-PageTable.md) | 逻辑→物理映射、TLB、Page Fault、HugePage 与 PagedAttention 类比 |
| 02 | [Pinned Memory 与异步 DMA](02-Pinned-Memory-and-DMA.md) | 为什么 `cudaMemcpyAsync` 和 RDMA MR 必须锁页、预分配复用策略 |
| 03 | [零拷贝：mmap、sendfile 与 GDR](03-ZeroCopy-Mmap-Sendfile-GDR.md) | 减少内核/用户态拷贝、`safetensors` 加载与 GPUDirect RDMA |

---

[上一专题：01 · 进程、线程与 NUMA](../01-process-and-numa/README.md) · [返回 03 · 操作系统与工程环境](../README.md) · [下一专题：03 · IO 多路复用与 epoll](../03-io-multiplexing/README.md)
