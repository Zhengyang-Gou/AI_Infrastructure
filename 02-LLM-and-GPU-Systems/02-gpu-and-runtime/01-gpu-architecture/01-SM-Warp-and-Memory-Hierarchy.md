---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 01 · SM、Warp 与存储带宽层级

> **这一篇学完要搞懂：** GPU 为什么适合并行矩阵乘却怕小批量碎片计算，以及从寄存器到 HBM 再到 NVLink/PCIe 每一层带宽到底差几个数量级。

## 1. 先看一个具体问题

为什么 FlashAttention 宁可多算一遍 $QK^T$（重计算），也要死命避免把 $N \times N$ 的注意力矩阵写回 HBM？因为 **SRAM（Shared Memory）带宽比 HBM 快约 10 倍，延迟低 10 倍以上**——算力很便宜，跨层搬数据极贵。

## 2. 它是怎么工作的？

### 2.1 执行层级（SIMT 模型）

```text
Grid (整个 Kernel) ──▶ 拆成多个 Thread Block (调度到不同 SM 上，不可跨 Block 同步)
                         └── 拆成多个 Warp (每 32 个线程锁步执行同一条指令 = 硬件调度最小单位)
```

- **SM（Streaming Multiprocessor）**：GPU 的核心计算单元（如 H100 有 132 个 SM），内部包含 CUDA Core、**Tensor Core（专门做矩阵乘加 MMA）**、寄存器堆（Registers）与片上 **Shared Memory（SRAM）**。
- **靠大量 Warp 切换隐藏延迟**：GPU 没有 CPU 那么大的 L1/L2 Cache，当 Warp A 发起 HBM 访存等待几百周期时，SM 调度器在 **1 个时钟周期内零开销切到 Warp B** 继续算。

### 2.2 存储与互联带宽金字塔（以 H100 SXM 为数量级锚点）

| 层级 | 典型容量 | 典型带宽（单向/双向参考） | 工程意义 |
| :--- | :--- | :--- | :--- |
| **Register / Shared Memory (SRAM)** | 每 SM ~256KB | ~20–30 TB/s（全芯片聚合） | FlashAttention 分块驻留区 |
| **L2 Cache** | ~50 MB | ~5–10 TB/s | 跨 SM 共享热权重/索引 |
| **HBM3（显存）** | 80 GB | **3.35 TB/s** | Decode 阶段核心瓶颈 |
| **NVLink 4.0（机内卡间）** | 跨卡互联 | **900 GB/s**（双向） | 机内 8 卡 TP All-Reduce |
| **PCIe Gen5 x16（CPU↔GPU）** | 主板总线 | **~64 GB/s**（单向） | H2D 拷贝、KV Swap 卸载瓶颈 |
| **RDMA / InfiniBand（机间）** | 跨节点 | **50 GB/s**（单张 400Gbps 网卡） | 跨机 EP All-to-All / PD 分离传输 |

## 3. 合上笔记自测

- [ ] 为什么 GPU 上一个 Thread Block 的大小通常设成 32 的整数倍（如 128、256）？
- [ ] 从速度由快到慢排列：PCIe、HBM、NVLink、Shared Memory、400Gbps RDMA。为什么 TP（张量并行）通常只局限在单机 8 卡 NVLink 内，很少跨机？
