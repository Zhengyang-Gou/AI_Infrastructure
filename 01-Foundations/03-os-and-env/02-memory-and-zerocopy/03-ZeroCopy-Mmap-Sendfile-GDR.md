---
module: 01-Foundations
submodule: 03-os-and-env
topic: 02-memory-and-zerocopy
done: false
---

# 03 · 零拷贝：mmap、sendfile 与 GDR

> **这一篇学完要搞懂：** 传统 IO 为什么浪费了多次 CPU 拷贝和上下文切换，以及 `mmap`、`sendfile` 和 GPUDirect RDMA（GDR）各自省掉了哪一步。

## 1. 先看一个具体问题

把一个 10GB 文件从磁盘读出来发给网卡，传统 `read() + write()` 要经历 **4 次上下文切换 + 4 次数据拷贝**（磁盘→内核页缓存→用户缓冲→内核 Socket 缓冲→网卡），CPU 全耗在毫无意义的搬砖上。

## 2. 它是怎么工作的？

不同零拷贝技术按场景逐步消减 CPU 参与：

```text
1. 传统 read+write (4次切换, 2 DMA + 2 CPU):
   磁盘 ─DMA─▶ 内核PageCache ─CPU─▶ 用户缓冲 ─CPU─▶ 内核Socket缓冲 ─DMA─▶ 网卡
2. mmap + write    (4次切换, 2 DMA + 1 CPU):
   磁盘 ─DMA─▶ 内核PageCache (与用户态共享虚拟映射，省1次CPU拷贝) ─CPU─▶ Socket缓冲 ─DMA─▶ 网卡
3. sendfile (SG)   (2次切换, 2 DMA + 0 CPU):
   磁盘 ─DMA─▶ 内核PageCache ─────────DMA直达(仅传描述符)─────────▶ 网卡 (0次CPU拷贝!)
4. 普通 RDMA (绕不开 Host):
   GPU HBM ─PCIe D2H─▶ Host DRAM (Pinned) ─PCIe─▶ RDMA 网卡 ──▶ 远端 (吃双倍 PCIe 与主机内存带宽!)
5. GPUDirect RDMA (GDR, 终极零拷贝):
   GPU HBM ─────────────── PCIe Switch 直达 RDMA 网卡 ───────────────▶ 远端 GPU HBM
```

- **`mmap`**：把文件直接映射到进程虚拟地址空间，按需缺页加载。大模型加载 `safetensors` 权重时广泛使用，省去用户态整份缓冲拷贝并支持多进程共享只读页。
- **`sendfile`**：数据完全留在内核态从页缓存直通网卡，零 CPU 拷贝，适合静态文件分发。
- **GPUDirect RDMA（GDR）**：AI 集群终极零拷贝——RDMA 网卡绕过 Host CPU 与 Host DRAM，直接通过 PCIe Switch DMA 读写 GPU HBM，是 **NCCL 跨机通信、DeepEP 与 PD 分离 KV 传输（Mooncake / NIXL）** 的底层基石。

## 3. 横向对比

| 零拷贝方式 | CPU 拷贝次数 | 典型 AI Infra 场景 |
| :--- | :--- | :--- |
| **`mmap`** | 省去内核→用户态拷贝 | `safetensors` 权重快速加载、多进程共享内存 |
| **`sendfile`** | 0 次 CPU 拷贝 | 静态文件/模型分片 HTTP 分发 |
| **GPUDirect RDMA** | 0 次 CPU 拷贝且绕过 Host 内存 | 多机 All-to-All、PD 分离 KV Cache 传输 |

## 4. 合上笔记自测

- [ ] 传统 `read + write` 的 4 次拷贝里，哪 2 次是 DMA、哪 2 次是 CPU 拷贝？
- [ ] GPUDirect RDMA 相比普通 RDMA（经 Host 内存拷贝）省掉了哪些路径和带宽瓶颈？
