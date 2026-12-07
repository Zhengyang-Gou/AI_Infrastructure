# 03 · 操作系统与工程环境

聚焦与多卡进程隔离、PagedAttention、CUDA 异步拷贝、RDMA 内存注册及高并发服务直接相关的操作系统底层机制与实操工具。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · 进程、线程与 NUMA](01-process-and-numa/README.md) | 进程/线程/协程切换开销、CoW 与 CUDA 禁用 `fork`、Linux NUMA 亲和性 | 3 篇 |
| [02 · 虚拟内存、锁页与零拷贝](02-memory-and-zerocopy/README.md) | 页表/TLB/HugePage、Pinned Memory 与 DMA、`mmap`/`sendfile`/GDR 零拷贝 | 3 篇 |
| [03 · IO 多路复用与 epoll](03-io-multiplexing/README.md) | `select`/`poll`/`epoll` 底层机制、LT vs ET 非阻塞循环 | 2 篇 |
| [04 · Linux 排障与 Docker 速查](04-linux-and-docker/README.md) | GPU/内存/网络排障速查表、Docker GPU 容器高频命令 | 2 篇 |

---

[上一节：02 · Infra 高频手撕](../02-infra-coding/README.md) · [返回 01 · Foundations](../README.md)
