---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 03 · Warp Divergence 与 Occupancy 权衡

> **这一篇学完要搞懂：** GPU SIMT 架构下分支分化为什么会直接砍半吞吐、SM 的寄存器与 SRAM 配额如何卡死 Occupancy，以及为什么 **100% Occupancy 往往不是最快解**。

## 1. 先看一个具体问题

你给一个 CUDA/Triton Kernel 调优，拼命压缩变量把 SM 的 **Occupancy（占用率）从 50% 拉到了 100%**，满怀期待一跑 benchmark——**性能反而慢了 15%**！为什么占用率变高了，算子反而变慢了？

## 2. Warp Divergence（线程束分支分化）

GPU 采用 **SIMT（单指令多线程）**：一个 Warp 里的 32 个线程**共享同一条指令发射器**，任意时刻只能执行同一条指令。

```text
if (thread_id % 2 == 0) {     // ❌ 同一个 Warp 内一半走 A、一半走 B！
    do_heavy_A();             // 周期 1..10: 偶数线程执行 A，奇数线程被屏蔽空等 (50% 算力浪费)
} else {
    do_heavy_B();             // 周期 11..20: 奇数线程执行 B，偶数线程被屏蔽空等 (50% 算力浪费)
}
```

- **优化准则**：
  1. 尽量让分支条件按 **Warp 边界（32 的倍数）对齐**（如 `if ((tid / 32) % 2 == 0)`），同一 Warp 内 32 个线程走同一条路，**0 分化**；
  2. 简单分支改为无分支算术或谓词选择（如 `tl.where` / 三目选择指令 `SEL`）。

## 3. Occupancy（占用率）与延迟隐藏

$$\text{Occupancy} = \frac{\text{SM 上实际常驻的活跃 Warp 数}}{\text{该 SM 硬件支持的最大 Warp 数（如 H100 为 64）}}$$

**谁会限制一个 SM 上能塞下多少个 Warp？（木桶效应取最小值）**
以 H100 单个 SM 为例（最大 64 Warp = 2048 线程，65,536 个 32-bit 寄存器，228 KB Shared Memory）：
1. **寄存器上限**：如果每个线程用了 **128 个寄存器**，则单 SM 最多装 $65536 / 128 = 512$ 线程 = 16 Warp → Occupancy 被卡死在 **$16 / 64 = 25\%$**！
2. **Shared Memory 上限**：如果每个 Block（256 线程 = 8 Warp）占了 **128 KB SRAM**，单 SM 塞不下 2 个 Block（$256 > 228\text{ KB}$），只能常驻 1 个 Block = 8 Warp → Occupancy 被卡死在 **$12.5\%$**！
3. **Block 大小不合理**：Block 设太小（如 32 线程），SM 的最大 Block 数上限（如 32 个 Block）还没填满 64 个 Warp 就先触顶了。

### 3.1 为什么 100% Occupancy 反而可能更慢？（核心工程权衡！）

GPU 靠在多个活跃 Warp 间零开销切换来隐藏 HBM 的几百周期延迟（Little's Law）。但**一旦活跃 Warp 数量已经足够盖住访存延迟（通常 30%~50% 就够了）**：
- 为了硬凑 100% Occupancy 强行削减每线程寄存器数量 → 导致编译器把临时变量溢出到极慢的 HBM（**Register Spilling**）！
- 或者强行缩小 FlashAttention / GEMM 的 Shared Memory 分块尺寸 $B_r, B_c$ → 导致片上数据复用率暴跌，**HBM 读写量翻倍**！

## 4. 一表总结

| 现象 | 根因 | 正确判断标准 |
| :--- | :--- | :--- |
| **Warp Divergence** | 同 Warp 内线程走不同 `if/else` 路径 | 看条件是否跨越 32 线程边界 |
| **低 Occupancy（< 25%）** | 单线程寄存器/SRAM 吃太满，不够 Warp 隐藏延迟 | 适当降分块或限制 `maxrregcount` |
| **盲目追 100% Occupancy** | 引发 Register Spilling 或降低 Tiling 复用率 | **以实测耗时 / 有效带宽为准，不唯 Occupancy 论** |

## 5. 合上笔记自测

- [ ] 为什么 `if (tid < 32)` 在 64 线程的 Block 里不会产生 Warp Divergence，而 `if (tid % 2 == 0)` 会？
- [ ] 假设某 SM 共有 65,536 个寄存器、上限 2048 线程，若你的 Kernel 每线程消耗 64 个寄存器，该 SM 仅受寄存器约束的最大理论 Occupancy 是多少？（答：$65536/64 = 1024$ 线程，50%）
- [ ] FlashAttention 为了把大块 $Q_i, K_j, V_j$ 塞进 SRAM，通常不会追求 100% Occupancy，背后权衡的是什么？
