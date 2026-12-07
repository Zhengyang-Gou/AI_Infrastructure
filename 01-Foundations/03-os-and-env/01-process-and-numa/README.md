# 01 · 进程、线程与 NUMA

理解多卡推理进程隔离与跨 Socket 硬件亲和性的操作系统底座。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [进程、线程与协程](01-Process-Thread-Coroutine.md) | 资源隔离边界、上下文切换开销（页表/TLB/Cache） |
| 02 | [CoW 与 fork / spawn](02-Fork-vs-Spawn-and-CoW.md) | 写时复制原理、为什么 CUDA 初始化后严禁 `fork` |
| 03 | [Linux NUMA 与 CPU 亲和性](03-Linux-NUMA-and-Affinity.md) | 双路服务器 PCIe/DRAM/GPU/NIC 拓扑与 `numactl` 绑定 |

---

[返回 03 · 操作系统与工程环境](../README.md) · [下一专题：02 · 虚拟内存、锁页与零拷贝](../02-memory-and-zerocopy/README.md)
