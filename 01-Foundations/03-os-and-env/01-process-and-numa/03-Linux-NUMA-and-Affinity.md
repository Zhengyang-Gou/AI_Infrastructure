---
module: 01-Foundations
submodule: 03-os-and-env
topic: 01-process-and-numa
done: false
---

# 03 · Linux NUMA 与 CPU 亲和性

> **这一篇学完要搞懂：** 双路（多 Socket）GPU 服务器里的 NUMA 拓扑结构，以及为什么把 GPU Worker 绑在本地 NUMA 节点能直接降低 H2D 和 RDMA 延迟。

## 1. 先看一个具体问题

一台双路 8 卡服务器上，GPU 0~3 和 RDMA 网卡 0 挂在 CPU Socket 0 下，GPU 4~7 和网卡 1 挂在 Socket 1 下。如果操作系统把管 GPU 0 的 Worker 调度到了 Socket 1 的 CPU 核上，每次 H2D 拷数据和控制面通信都要横穿 Socket 间的互联总线（UPI/xGMI），带宽骤降、尾延迟飙升。

## 2. 它是怎么工作的？

```text
[CPU Socket 0] ── 本地内存 DRAM 0 (低延迟)    [CPU Socket 1] ── 本地内存 DRAM 1 (低延迟)
      │                                            │
  PCIe Root 0                                  PCIe Root 1
   ├── GPU 0..3                                 ├── GPU 4..7
   └── NIC 0 (RDMA)                             └── NIC 1 (RDMA)
      └─────────────── 跨 NUMA 互联 (UPI / xGMI，跳数多、带宽低) ───────────────┘
```

- **NUMA（Non-Uniform Memory Access）**：CPU 访问自己直连的本地内存最快，访问另一颗 CPU 的远端内存需要跨互联总线，延迟高且挤占带宽。
- **工程铁律**：管理哪张 GPU / 哪张 RDMA 网卡的进程，就把它的 **CPU 核和内存分配绑定到同一颗 NUMA 节点**（配合 `nvidia-smi topo -m` 确认亲和关系）。

## 3. 常用查看与绑定命令

```bash
# 查看机器有几个 NUMA 节点、各自对应哪些 CPU 核与内存距离矩阵
numactl --hardware

# 查看 GPU 0 对应的 NUMA 节点与 PCIe/NIC 拓扑
nvidia-smi topo -m

# 将 Worker 绑定到 NUMA 0 的 CPU 核与本地内存运行
numactl --cpunodebind=0 --membind=0 python worker.py

# 将进程绑定到指定 CPU 核心（0-15）
taskset -c 0-15 python worker.py
```

## 4. 合上笔记自测

- [ ] 为什么在双路 8 卡服务器上，把 8 个 GPU Worker 放任 OS 自由调度会导致卡间延迟不均衡？
- [ ] 如何确认某张 GPU 和某张 RDMA 网卡是否挂在同一个 NUMA 节点（甚至同一个 PCIe Switch）下？
