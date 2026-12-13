---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 04 · Occupancy、Wave Quantization 与 Warp Stalls

> **这一篇学完要搞懂：** SM 四维资源木桶如何卡死 Occupancy、为什么 **100% Occupancy 往往不是最快解**、**Wave Quantization（波次量化尾效应）** 如何在 Decode 小 Batch 下让耗时凭空翻倍，以及如何用 **Warp Stall Reasons** 直接看懂 `ncu` 性能诊断。

## 1. 先看两个反直觉的性能现场

1. **Occupancy 陷阱**：你拼命压缩变量把 SM 的 Occupancy 从 50% 拉到 **100%**，结果 Kernel 反而**慢了 15%**！
2. **波次尾效应**：在 **132 个 SM 的 H100** 上，同样的 Decode 算子把并发从 `Batch = 132` 只加 1 条变成 `Batch = 133`，单步耗时不是涨 0.7%，而是**突然暴涨接近 2 倍**！

搞透 **SM 级资源木桶（Occupancy）**、**芯片级波次调度（Wave Quantization）** 与 **指令级停顿原因（Warp Stalls）**，这两个现象迎刃而解。

## 2. Occupancy 四维资源木桶模型

$$\text{Occupancy} = \frac{\text{单 SM 实际常驻活跃 Warp 数}}{\text{单 SM 硬件最大支持 Warp 数（H100 为 64）}}$$

单个 SM 上最终能塞进几个 Block，由 **4 项硬件配额的木桶短板（取最小值）** 决定。以 **H100 单个 SM** 为例：
- 最大活跃线程 / Warp：**2048 线程（64 Warp）**
- 最大常驻 Block 数：**32 个 Block**
- 32-bit 寄存器总量：**65,536 个（256 KB）**
- 最大 Shared Memory：**228 KB**

**现场算两笔木桶账（设每 Block = 256 线程 = 8 Warp）：**
1. **卡在寄存器**：若编译器分配每线程 **128 个寄存器**，则单 Block 吃 `256 × 128 = 32,768` 个寄存器 → 单 SM 最多塞 `65536 / 32768 = 2` 个 Block = 16 Warp → **Occupancy 被卡死在 $16 / 64 = \mathbf{25\%}$**！
2. **卡在 Shared Memory**：若为了增大 Triton `num_stages` 让单 Block 吃掉 **120 KB SMEM**，2 个 Block 要 240 KB > 228 KB → 单 SM 只能塞 **1 个 Block = 8 Warp** → **Occupancy 跌至 $\mathbf{12.5\%}$**！
3. **卡在 Block 上限**：若 Block 设太小（如 32 线程 = 1 Warp），塞满 32 个 Block 上限也才 32 Warp，**Occupancy 封顶 50%**。

### 2.1 为什么 100% Occupancy 往往不是最优解？（Little's Law 权衡）

根据 **Little's Law**（在途请求数 = 带宽 × 延迟），GPU 只需要足够多的活跃 Warp 来隐藏 HBM 的几百周期延迟（对多数算子而言，**30%–50% Occupancy 就已足够把流水线喂饱**）。超过拐点后硬凑 100% Occupancy 会带来两大反噬：
- **触发 Register Spilling**：强行压低 `maxrregcount` 让每线程寄存器不够用，编译器把热变量踢进极慢的 **Local Memory（HBM）**，性能断崖暴跌；
- **缩小片上 Tiling 尺寸**：强行砍小 GEMM / FlashAttention 的 Shared Memory 分块 $B_r, B_c$，片上数据复用率暴跌，**HBM 总读写量翻倍**！

> **铁律**：高算术强度算子（GEMM / FlashAttention）通常宁可 **25%–50% Occupancy** 换取超大寄存器累加器与大 SMEM Tile；而极度 Memory-bound 的简单逐元素算子才需要较高 Occupancy 来多发并行访存隐藏延迟。

## 3. Wave Quantization（波次量化尾效应）

Occupancy 只看**单个 SM** 塞满没，**Wave Quantization 看的是全卡所有 SM 有没有干活不均**！

设全卡有 $N_{\text{SM}}$ 个 SM（H100 为 **132**），每个 SM 最多同时常驻 $B_{\text{per\_SM}}$ 个 Block，则全卡一次并行吞吐的 Block 上限称为 **1 个 Wave（波次）**：

$$\text{Wave Size} = N_{\text{SM}} \times B_{\text{per\_SM}}$$

```text
设 H100 (132 SM)，每 SM 最多装 1 个大 Block → Wave Size = 132：

Grid = 132 Blocks:  [ SM 0 .. SM 131 全满干活 ]                      ──▶ 1 Wave (耗时 1.0x)
Grid = 133 Blocks:  [ SM 0 .. SM 131 全满干活 ] [ 仅 SM 0 干活, 131 个 SM 空转! ] ──▶ 2 Waves (耗时 ~2.0x!)
```

- **大模型推理中的两大重灾区**：
  1. **Decode 小 Batch Attention**：假设 `Batch = 1`，`n_kv = 8`（GQA），如果按 `(Batch, n_kv)` 切 Grid 只起 **8 个 Block**，H100 上 **124 个 SM 全在围观空转**（利用率 6%）！这就是 **FlashDecoding（Split-KV）** 必须沿着长序列 $T$ 再切出几十段并行 Block 把 132 个 SM 喂饱的根本原因。
  2. **GEMM / Fused MoE Tile 切分**：选大 Tile 虽然复用率高，但 Grid 总 Block 数太少（如 140 个）就会踩中严重的 Wave Quantization；工程上常结合 **Split-K** 或 **Persistent Kernel（恰好起 132 个常驻 Block，内部循环动态领 Tile）** 来抹平波次尾效应。

## 4. Warp Stall Reasons：把 GPU 架构直接连到 `ncu` 性能剖析

在 Nsight Compute（`ncu`）里看一个 Kernel 为什么没跑满，最核心的面板就是 **Warp State Statistics（Warp 停顿原因分布）**——它精确告诉你每个周期里，活跃 Warp 到底卡在硬件的哪根管子上：

| Warp Stall 原因 | 硬件上在等什么？ | 典型现象与对症优化手段 |
| :--- | :--- | :--- |
| **`Stall Long Scoreboard`** | **等 HBM / L2 全局访存返回**（几百周期） | **Memory Bound 铁证！** 检查合并访存与 `LDG.128`、提高 L2 复用（Block Swizzling）、增大 `num_stages` 异步预取，或适度提高 Occupancy 藏延迟 |
| **`Stall Short Scoreboard`** | **等 Shared Memory、SFU（`exp`/`rsqrt`）或 Warp Shuffle 返回** | 检查 SMEM Bank Conflict（加 Padding/Swizzle），或将 SFU `exp` 计算与 Tensor Core 交错重叠 |
| **`Stall Barrier`** | **卡在 `__syncthreads()` 栅栏处** | Block 内各 Warp 负载不均（如某 Warp 发生严重分支分化或尾部空转），缩小 Block 或均衡分配任务 |
| **`Stall Math Pipe Throttle`** | **Tensor Core / CUDA Core 管线已打满，排队等发射** | **好消息（Compute Bound）！** 说明计算单元已经接近物理极限，下一步只能靠降精度（FP16 → FP8/FP4）或减少算法冗余 FLOPs |
| **`Stall Wait` / `Not Selected`** | 等前一条短指令数据依赖 / 就绪 Warp 太多排队等调度器 | 展开循环（`#pragma unroll`）增加指令级并行（ILP），`Not Selected` 过高说明 Occupancy 已经非常充裕无需再提 |

## 5. 合上笔记自测

- [ ] H100 单 SM 有 65,536 个寄存器、上限 2048 线程（64 Warp）；若某 Kernel 每线程用 64 个寄存器、每 Block 256 线程且耗 64 KB SMEM（上限 228 KB），它的理论最大 Occupancy 由哪个资源决定？是多少？
- [ ] 为什么在长上下文、小 Batch（如 `B=1, n_kv=8`）的 Decode 阶段，标准 FlashAttention 在 H100 上有效带宽极低，而 **FlashDecoding（Split-KV）** 能立刻提速数倍？
- [ ] 用 `ncu` 抓出一个算子，发现 `Stall Long Scoreboard` 占了 65%，而 `Stall Math Pipe Throttle` 只有 5%，这说明什么瓶颈？应优先尝试哪两类优化？

> [!note]- 参考答案
>
> 1. **受 Shared Memory 约束，理论最大 Occupancy = 37.5%**：① 寄存器约束：$65536 / (256 \times 64) = 4$ 个 Block（32 Warp，50%）；② SMEM 约束：$\lfloor 228 / 64 \rfloor = 3$ 个 Block（24 Warp，37.5%）——木桶效应取最小值，真正卡死它的是 **Shared Memory（3 个 Block = 24 Warp = 37.5%）**，而不是寄存器！
>
> 2. **严重的 SM 欠载与波次空转**：按 `(B, n_kv)` 切分总共只启动 8 个 Thread Block，H100 的 132 个 SM 里有 124 个彻底闲置，单靠 8 个 SM 根本打不满 3.35 TB/s 的全卡 HBM 带宽；FlashDecoding 把长 KV 序列切成多个 Chunk 分发给上百个 Block 并行读 HBM、最后合并，瞬间把所有 SM 和 HBM 通道打满。
>
> 3. **典型的 HBM 访存延迟/带宽受限（Memory Bound）**：大量 Warp 在苦等全局显存数据返回，算力单元极度空闲。优先优化方向：① 检查 HBM 合并访存、向量化（`LDG.128`）与 L2 Block Swizzling 减少冗余读；② 引入 `cp.async` / 调高 `num_stages` 预取，或在不触发 Spilling 的前提下提高 Occupancy 增加可切换 Warp 数来掩盖长延迟。

[返回专题目录](README.md) · [上一篇：Warp 执行模型与片内通信原语](03-Warp-Execution-and-Communication.md) · [下一专题：02 · Hopper / Blackwell 与单机拓扑](../02-hopper-blackwell-and-topology/README.md)
