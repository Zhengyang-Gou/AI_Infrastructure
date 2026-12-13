---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 03 · Warp 执行模型与片内通信原语

> **这一篇学完要搞懂：** Volta 之后的 **ITS（独立线程调度）** 改变了什么、Warp Divergence 的真实代价，以及 GPU 上**三级线程通信（Warp Shuffle → Shared Memory + `__syncthreads` → 跨 Block 边界）**在 Softmax / RMSNorm 中的工业标准写法。

## 1. 先看一个具体问题

手写 **RMSNorm** 或 **Online Softmax** 时，需要把一整行（如 4096 维）的最大值和总和归约出来：
1. 为什么高手在 32 线程内部做求和，**绝不用 Shared Memory**，而是用 5 行 `__shfl_xor_sync`？
2. 为什么不能在 Kernel 里写一个 `while (flag[other_block] == 0) {}` 去等另一个 Thread Block 算完？

搞懂 GPU 的 **SIMT 执行模型** 与 **三级同步边界**，这两个问题一眼就能答穿。

## 2. SIMT 演进：从死板锁步到 ITS（Independent Thread Scheduling）

GPU 采用 **SIMT（Single Instruction, Multiple Threads）**：一个 Warp（32 线程）共享指令发射器，但从 **Volta（V100）及之后的 Ampere/Hopper/Blackwell** 起，硬件不再是简单的“全 Warp 共用 1 个 PC（程序计数器）”，而是升级为 **ITS（Independent Thread Scheduling）**：

- **每个线程拥有独立的 PC 和调用栈**：允许同 Warp 内不同分支的线程以更细粒度交错推进，并在合适时机重新汇合（Reconvergence）；
- **工程红线（隐式锁步已死！）**：Volta 之前老代码常默认“同 Warp 32 线程天然同步”，写完 Shared Memory 不加同步直接让相邻 lane 读；在 Volta+ ITS 下，这会引发**数据竞争甚至死锁**！因此所有 Warp 级通信原语现在都强制带 `_sync` 后缀并显式传入活跃掩码（如 `0xffffffff`），必要时显式调用 `__syncwarp()`。

## 3. Warp Divergence（线程束分支分化）

即便有了 ITS，同一时钟周期内 Warp Scheduler 依然只能发射**一条指令**——如果同 Warp 内线程走入不同分支，硬件通过 **Active Mask（活跃掩码）** 串行执行两条路径，未命中的线程被静默屏蔽空等：

```text
if (tid % 2 == 0) {           // ❌ 同 Warp 内一半走 A、一半走 B！
    do_heavy_A();             // 周期 1..10: 偶数 lane 活跃，奇数 lane 被 mask 屏蔽 (50% 算力浪费)
} else {
    do_heavy_B();             // 周期 11..20: 奇数 lane 活跃，偶数 lane 被 mask 屏蔽 (50% 算力浪费)
}
```

**优化三原则：**
1. **按 Warp 边界（32 的倍数）对齐分支**：如 `if ((tid / 32) % 2 == 0)`，同 Warp 内 32 线程走向完全一致，**0 分化**（FlashAttention-3 的 Producer/Consumer **Warp Specialization** 正是按整 Warp 分支实现的！）。
2. **短分支改无分支谓词指令**：简单赋值用 `tl.where` / 三目运算符，编译器生成单条无分支 `SEL` 谓词指令，不切控制流。
3. **尾部边界掩码的正确认知**：处理变长序列（如 `if (idx < N)`）时，**只有最后那个跨过 `N` 的尾部 Warp 会分化**，前面成百上千个完整 Warp 零分化，对整体性能几乎无伤。

## 4. GPU 三级通信与同步原语（核心对照）

GPU 硬件按物理范围把线程通信分成截然不同的三层——**越往内层越快，越往外层代价呈指数级上升**：

| 通信范围 | 推荐原语 | 物理通路 | 延迟与特点 | 典型大模型算子场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Warp 内（32 线程）** | **Warp Shuffle**（`__shfl_xor_sync` / `__shfl_down_sync`） | **寄存器 ↔ 寄存器直传** | **极快（~数周期）**，0 SMEM、0 Bank Conflict、无需 `__syncthreads` | Softmax 局部 Max/Sum、RMSNorm 平方和归约 |
| **Block 内（跨 Warp）** | **Shared Memory + `__syncthreads()`** | SM 片上 SRAM | 中等（~几十周期），需全 Block 抵达栅栏 | Block 级两级归约、GEMM/FlashAttention Tile 共享 |
| **Grid 内（跨 Block）** | **拆分 Kernel** / HBM 原子操作 / Cooperative Groups | **HBM / L2 全局显存** | **极慢（微秒级）**，硬件默认不保证所有 Block 同时在 SM 上！ | FlashDecoding Split-KV 二次归约、全局 Top-k |

### 4.1 工业标配：Warp Shuffle 蝶形归约 + 两级 Block 归约

在 32 线程内求和，只需 **$\log_2 32 = 5$ 步**蝶形异或交换，全程在寄存器里完成：

```cuda
// 第一级：Warp 内 5 步蝶形归约（全程寄存器直传，零 SMEM / 零 Bank Conflict）
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val; // 执行完后，32 个 lane 都拿到整 Warp 的总和！
}
```

如果一个 Block 有 256 线程（8 个 Warp），工业级 **RMSNorm / Fused Softmax** 采用标准**两级归约**：
1. **第一级（Warp 内）**：8 个 Warp 各自用 `warp_reduce_sum()` 在寄存器里把 32 个数缩成 1 个数；
2. **第二级（跨 Warp）**：每个 Warp 的 `lane 0` 把结果写进极小的 `shared float smem[8]` → `__syncthreads()` → 仅由 **Warp 0** 读出这 8 个数再跑一遍 `warp_reduce_sum()`，瞬间算出全 Block 256 线程的总和！（只用了 32 字节 SMEM 和 1 次 `__syncthreads()`！）

### 4.2 为什么绝不能用 HBM 标志位强行做“跨 Block 忙等同步”？
- GPU 调度器按 SM 空闲容量分批把 Block 塞进 SM 执行，**完全不保证 Grid 里所有 Block 同时常驻 SM**；
- 如果 Block 0 占着 SM 在 `while (!ready[Block 500])` 死等，而 Block 500 因为 SM 已满正排在硬件调度队列外面进不来，**整张 GPU 直接永久死锁（Hang）**！
- **正确做法**：要么拆成两个顺序 Kernel（如 **FlashDecoding** 第 1 个 Kernel 按 Split-KV 并行算局部输出与 LSE 写 HBM，第 2 个轻量 Combine Kernel 做全局归约），要么使用 `atomicAdd` 无阻塞累加，或确保 Grid 规模小于全卡最大常驻 Block 数并启用 `cudaLaunchCooperativeKernel`。

## 5. 合上笔记自测

- [ ] 为什么在 Volta 及之后的架构上，Warp Shuffle 必须用带 `_sync` 后缀的 `__shfl_xor_sync(mask, ...)`？
- [ ] 在 256 线程（8 Warp）的 Block 里做 RMSNorm 平方和归约，为什么“Warp Shuffle + 极小 SMEM 二次归约”比“全部 256 线程直接进 SMEM 树形归约”快得多？
- [ ] 如果你在 Kernel 里让 Block 0 自旋等待最后一个 Block 写完 HBM 标志位再继续，为什么在小 Grid 上可能“侥幸跑通”，一旦 Grid 变大就立刻死锁？

> [!note]- 参考答案
>
> 1. **Volta+ 引入了 ITS（独立线程调度）**：同 Warp 内线程拥有独立 PC，硬件不再保证隐式锁步收敛；`_sync` 版本显式传入活跃线程掩码 `mask`，强制让参与交换的线程在读取对方寄存器前同步到位，避免数据竞争与死锁。
>
> 2. **大幅削减 SMEM 访问、Bank Conflict 与 `__syncthreads()` 次数**：纯 SMEM 树形归约需要 256 次 SMEM 写 + 8 轮循环同步；两级归约把前 5 步全部压在零延迟的寄存器 Shuffle 内完成，仅需 8 次 SMEM 写和 **1 次** `__syncthreads()`，几乎不吃 SRAM 也不拖慢流水线。
>
> 3. **超出全卡常驻 Block 上限时发生调度死锁**：小 Grid 时所有 Block 恰好同时装进了 SM，所以能侥幸互见；大 Grid 时先启动的 Block 占满所有 SM 并进入 `while` 忙等永不退出，后续被等待的 Block 根本无法被调度上 SM 执行，形成不可解的循环等待死锁。

[返回专题目录](README.md) · [上一篇：合并访存、Bank Conflict 与异步流水线](02-Memory-Access-and-Async-Pipeline.md) · [下一篇：Occupancy、Wave Quantization 与 Warp Stalls](04-Occupancy-Wave-Quantization-and-Stalls.md)
