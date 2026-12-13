---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 01 · SM 微架构、Tensor Core 与存储层级

> **这一篇学完要搞懂：** 单个 SM 内部到底如何划分为 4 个 Sub-partition 协同工作，CUDA Core / Tensor Core / SFU 三类单元之间为什么存在 15 倍以上的算力鸿沟，以及 Register、统一 L1/SRAM、Local Memory、L2 与 HBM 每一层的真实物理定位。

## 1. 先看一个具体问题

写大模型推理算子时有三个经典直觉谜题：
1. 为什么 **FlashAttention** 宁可重算一遍 $QK^T$，也要死命避免把 $S \times S$ 矩阵写回 HBM？
2. 为什么 **RMSNorm / Softmax** 的 FLOPs 连 GEMM 的 1% 都不到，不融合却能吃掉 20% 以上的推理耗时？
3. 为什么 CUDA / Triton 里一个 Thread Block 通常至少设成 **128 线程（4 个 Warp）**，而不是 32 线程？

答案全藏在 **SM 内部微架构** 和 **片上存储金字塔** 里。

## 2. 执行层级与 SM 内部 4 分区微架构

软件上我们向 GPU 提交一个 **Grid**，拆成若干 **Thread Block** 分配给不同的 **SM（Streaming Multiprocessor，如 H100 共 132 个 SM）**，再按每 32 个线程切分为硬件最小调度单位 **Warp**。

把**单个 SM**（以 Ampere / Hopper 通用微架构为例）拆开看，它并不是铁板一块，而是内部切分为 **4 个对称的 Processing Block（Sub-partition）**，共享底部的统一片上 SRAM（L1 / Shared Memory）：

```text
┌────────────────────────────── 单个 SM (Streaming Multiprocessor) ──────────────────────────────┐
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐               │
│  │ Sub-partition 0│  │ Sub-partition 1│  │ Sub-partition 2│  │ Sub-partition 3│               │
│  │ ────────────── │  │ ────────────── │  │ ────────────── │  │ ────────────── │               │
│  │ Warp Scheduler │  │ Warp Scheduler │  │ Warp Scheduler │  │ Warp Scheduler │  ◀ 4 路发射   │
│  │ Dispatch Unit  │  │ Dispatch Unit  │  │ Dispatch Unit  │  │ Dispatch Unit  │               │
│  │ 16K×32b Regs   │  │ 16K×32b Regs   │  │ 16K×32b Regs   │  │ 16K×32b Regs   │  ◀ 共 256 KB  │
│  │ FP32 / INT32   │  │ FP32 / INT32   │  │ FP32 / INT32   │  │ FP32 / INT32   │               │
│  │ Tensor Core    │  │ Tensor Core    │  │ Tensor Core    │  │ Tensor Core    │  ◀ 4 个 TC    │
│  │ LD/ST + SFU    │  │ LD/ST + SFU    │  │ LD/ST + SFU    │  │ LD/ST + SFU    │               │
│  └────────────────┘  └────────────────┘  └────────────────┘  └────────────────┘               │
│  ┌──────────────────────────────────────────────────────────────────────────────────────────┐ │
│  │         统一片上 SRAM：L1 Data Cache + Shared Memory（H100 合计 256 KB，SMEM 最高 228 KB） │ │
│  └──────────────────────────────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                 L2 Cache (H100 ~50 MB，全卡 SM 共享)
                                              │
                                  HBM3 显存 (H100 80 GB, 3.35 TB/s)
```

从这张图直接推导出两条硬核工程结论：
1. **为什么 Block 至少要 4 个 Warp（128 线程）**：每个 SM 有 **4 个 Warp Scheduler**，每个时钟周期最多从 4 个分区各发射 1 条指令。如果一个 Block 只有 1 个 Warp 且 SM 上只常驻这 1 个 Block，另外 3 个分区的硬件直接闲置 75%！
2. **零开销上下文切换（Zero-Overhead Context Switch）**：一个 SM 的寄存器堆（65,536 个 32-bit 寄存器 = 256 KB）被**静态切分给所有常驻 Warp**。当 Warp A 发起 HBM 读请求需要等几百周期时，Warp Scheduler 在 **1 个时钟周期内**直接切换到同分区内已就绪的 Warp B 发射指令，无需像 CPU 那样保存/恢复寄存器栈。

## 3. 三类计算单元与 15× 算力鸿沟

同一个 Sub-partition 里并排站着三种计算流水线，吞吐差距极其悬殊（以 **H100 SXM** 为锚点）：

| 计算单元 | 负责什么运算 | H100 峰值吞吐参考 | 在大模型推理中的角色与瓶颈 |
| :--- | :--- | :--- | :--- |
| **Tensor Core** | 矩阵乘加（MMA：$D = A \times B + C$） | **989 TFLOPS** (FP16/BF16)<br>**1979 TFLOPS** (FP8) | 扛起 95%+ FLOPs（QKV/O 投影、MLP、$QK^T$/$PV$）；吞吐压倒性领先 |
| **CUDA Core** | 标量/向量 FP32、INT32 算术与地址计算 | **~67 TFLOPS** (FP32) | 残差相加、RoPE、偏置、索引计算；算力仅为 Tensor Core FP16 的 **1/15** |
| **SFU（特殊函数单元）** | 超越函数 `exp2`、`log2`、`rsqrt`、`sin`/`cos` | 仅为 FP32 CUDA Core 的 **1/4**（约 ~16 TFLOPS 级） | **Softmax 的 `exp` 与 RMSNorm 的 `rsqrt`**；长序列 Attention 中极易成为隐藏瓶颈！ |

### 3.1 Tensor Core 的真实工作方式（Warp 级 MMA）

初学者常以为 Tensor Core 是“每个线程调一次乘法指令”，其实完全不是：
- **Warp 级协同指令（Ampere `mma.sync`）**：必须由 **整个 Warp（32 个线程）共同协作**执行一条矩阵乘加指令（如 `mma.sync.aligned.m16n8k16`，一次算出 $16 \times 8$ 结果矩阵）；
- **Fragment 分布式存储**：输入矩阵 $A$、$B$ 和累加器 $C/D$ 并不是存在某一个线程里，而是按硬件固定映射被打散存在 **32 个线程各自的寄存器（Fragment）** 里；
- **维度对齐硬约束**：Tensor Core 要求矩阵的 $M, N, K$ 维度满足 **8 或 16 的倍数**（FP8/INT8 往往要求 16/32 对齐）。这就是为什么很多模型词表大小（如 pad 到 64 的倍数）与 MoE 分桶都要向上对齐——一旦不对齐，要么触发昂贵的边界掩码，要么退化回慢 15 倍的 CUDA Core！

> **演进预告**：Hopper 将 Tensor Core 升级为 4-Warp（128 线程）异步协作的 **WGMMA**，Blackwell 引入专用累加器 **TMEM**，详见 [02 · Hopper / Blackwell 与单机拓扑](../02-hopper-blackwell-and-topology/README.md)。

## 4. 完整存储与互联带宽金字塔

切记：**不要把 Register 和 Shared Memory 混为一谈，也不要被 Local Memory 的名字骗了！**

| 层级 | 物理位置与归属 | H100 典型容量 | 典型带宽 / 延迟参考 | 关键工程特性 |
| :--- | :--- | :--- | :--- | :--- |
| **Register File** | SM 内部（线程私有） | **256 KB / SM**<br>（每线程最多 255×32b） | 最高（~百 TB/s 级），**~1 周期** | 真正最快片上存储；存 MMA 累加器与热变量，用超了会 **Spill 到 HBM** |
| **Shared Memory / L1** | SM 内部（统一物理 SRAM） | **256 KB / SM**<br>（SMEM 最高配 228 KB） | ~20–30 TB/s（全卡），**~20–30 周期** | **L1 与 SMEM 共享同一块硬件可动态切分**；FlashAttention 分块驻留区 |
| **Local Memory** | **物理在 HBM**（经 L1/L2 缓存） | 显存空间 | 同 HBM（**~几百周期**） | **经典大坑！** 名字叫 Local，实际是线程私有的 HBM 溢出区（Register Spilling 或非静态下标数组会落到这里） |
| **L2 Cache** | GPU 芯片全局（全 SM 共享） | **~50 MB** | ~5–10 TB/s，**~200 周期** | 跨 SM 共享热权重与索引；支持 L2 Persistence 驻留热数据 |
| **HBM3（Global）** | 独立堆叠显存颗粒 | **80 GB** | **3.35 TB/s**，**~400–600 周期** | 存放模型权重与 KV Cache；**Decode 阶段绝对瓶颈** |
| **NVLink 4.0** | 机内 GPU↔GPU | 跨卡互联 | **900 GB/s**（双向） | 机内 8 卡 TP All-Reduce / 单机 EP |
| **PCIe Gen5 x16** | CPU↔GPU 主板总线 | Host 互联 | **~64 GB/s**（单向） | H2D 输入拷贝、KV 卸载到 Host DRAM 瓶颈 |
| **RDMA (IB/RoCEv2)** | 跨机 NIC↔NIC | 跨节点互联 | **50 GB/s**（单 400Gbps 口） | 跨机 EP All-to-All / PD 分离 KV 传输 |

## 5. 合上笔记自测

- [ ] 为什么一个 SM 内部划分为 4 个 Sub-partition 后，Thread Block 大小通常至少设为 128 线程（4 个 Warp）？
- [ ] 在 H100 上，为什么 FlashAttention 的 Softmax（`exp`）算力占比看起来极小，却经常成为仅次于 GEMM 的真实瓶颈？
- [ ] **Local Memory** 的物理位置在哪里？什么代码写法会悄悄把变量踢进 Local Memory 导致性能暴跌？
- [ ] 为什么 Tensor Core 的 `mma` 指令要求矩阵维度按 8 / 16 对齐，且必须以 Warp 为单位协同执行？

> [!note]- 参考答案
>
> 1. **喂满单 SM 的 4 个 Warp Scheduler 发射槽**：每个 Sub-partition 拥有 1 个独立 Warp Scheduler，单周期每 SM 最多同时向 4 个分区各发射 1 条指令。若 Block 少于 4 个 Warp 且 SM 上仅驻留单个 Block，就会有分区长期空转，无法发挥全 SM 吞吐。
>
> 2. **SFU 吞吐远低于 Tensor Core（存在两个数量级差距）**：Softmax 里的 `exp` 走的是特殊函数单元 SFU，其吞吐只有 FP32 CUDA Core 的 1/4、不到 FP16 Tensor Core 的 1/50。随着 Tensor Core 算力越来越快，非矩阵的 `exp` / `rsqrt` 越来越容易成为短板（这也是 FlashAttention-3 要用 Warp Specialization 让 Softmax 与 WGMMA 异步重叠的根因）。
>
> 3. **物理位置在 HBM 显存（仅经过 L1/L2 缓存）**：触发原因主要有二——① 单线程占用寄存器过多（超 255 个或受限于 `maxrregcount`）引发 **Register Spilling**；② 在 Kernel 里声明了局部数组但用运行期动态变量去索引它（编译器无法映射到固定寄存器编号，被迫放进 Local Memory）。
>
> 4. **硬件电路按固定矩阵块（如 `16×8×16`）连线**：Tensor Core 一次性对整个 Tile 做硬件点积累加，输入与输出矩阵的各个元素被硬连线分散在同 Warp 32 个线程的寄存器（Fragment）中，因此必须由整个 Warp 协同执行；不按 8/16 对齐会导致无法匹配硬件 MMA 形状，被迫补零 Padding 或退回慢 15 倍的 CUDA Core。

[返回专题目录](README.md) · [上一篇：GPU 整卡硬件组成与宏观架构](00-GPU-Hardware-Composition.md) · [下一篇：合并访存、Bank Conflict 与异步流水线](02-Memory-Access-and-Async-Pipeline.md)
