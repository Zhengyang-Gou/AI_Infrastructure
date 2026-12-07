---
module: 01-Foundations
submodule: 03-os-and-env
topic: 02-memory-and-zerocopy
done: false
---

# 01 · 虚拟内存、页表与 HugePage

> **这一篇学完要搞懂：** 虚拟地址怎么通过页表和 TLB 翻译成物理地址、大页内存（HugePage）省掉了什么开销，以及它与 PagedAttention 的同源关系。

## 1. 先看一个具体问题

程序里申请了一段连续的 100MB 内存，但物理内存早已被其他进程切得七零八落，根本找不出 100MB 连续物理空间——操作系统通过**虚拟内存分页**让“逻辑上连续、物理上零散”成为可能。

## 2. 它是怎么工作的？

OS 把内存切成固定大小的页（默认 **4KB**），进程访问虚拟地址时由硬件 **MMU + TLB（快表缓存）** 翻译：

```text
虚拟地址 = [虚拟页号 VPN | 页内偏移 Offset]
               │
               ▼
         先查 TLB (命中 ~1 周期直出物理地址)
               │ Miss
               ▼
         查多级页表 (x86-64 需 4 次访存) ──▶ 物理页帧号 PFN + Offset
               │ 页不在物理内存
               ▼
         触发 Page Fault（缺页中断，从磁盘换入或延迟分配）
```

- **HugePage（大页：2MB / 1GB）**：对于 100GB 内存，4KB 页需要 2500 万条页表项（TLB 极易 Miss）；换成 2MB 大页，页表项骤降 **512 倍**，大幅减少 TLB Miss（高性能数据库、RDMA 内存池、DPDK 标配）。
- **与 PagedAttention 同源**：vLLM 把逻辑 Token 序列按 `block_size` 分页，通过 `BlockTable` 映射到零散的物理 KV Block，消除外部显存碎片。

## 3. 容易混的概念对比

| 概念 | 对应 OS 机制 | 对应 vLLM PagedAttention |
| :--- | :--- | :--- |
| **逻辑连续视图** | 进程虚拟地址空间 | 请求的连续 Token 上下文 |
| **映射表** | 多级页表（Page Table） | 请求的 `BlockTable` |
| **最小分配单元** | 物理页帧（4KB / 2MB） | 物理 KV Block（如 16 Tokens） |

## 4. 合上笔记自测

- [ ] 为什么 Linux 用多级页表而不用一张扁平的一级大数组页表？（提示：64 位地址空间下省内存）
- [ ] 开启 2MB HugePage 为什么能提升大内存访问和 RDMA 性能？它的代价是什么（内部碎片）？
