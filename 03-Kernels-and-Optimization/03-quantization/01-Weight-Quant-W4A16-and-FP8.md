---
module: 03-Kernels-and-Optimization
submodule: 03-quantization
topic: 03-quantization
done: false
---

# 01 · 权重量化：W4A16 与 FP8

> **这一篇学完要搞懂：** W4A16 和 W8A8（FP8）在硬件执行路径上的本质区别，以及为什么线上要根据「你是 Prefill 重还是 Decode 重」来选量化格式。

## 1. 先看一个具体问题

有人把 Llama-70B 做了 **W4A16（AWQ/GPTQ）** 量化，发现单请求 Decode 速度飙升了近 3 倍；但压测大 Prompt Prefill 时却发现**速度甚至比 FP16 还略慢**——为什么？

## 2. 它是怎么工作的？

### 2.1 W4A16（Weight-Only 4-bit 权重量化，Activation 保持 FP16）

```text
HBM 读取 INT4 权重 (体积仅 FP16 的 1/4!) ──▶ 在寄存器里实时反量化成 FP16 ──▶ 跑 FP16 Tensor Core
```

- **Decode（访存受限）**：瓶颈在 HBM 搬权重，体积变 1/4 → **理论提速接近 4x**（实际约 2.5~3.5x，算力完全盖得住反量化开销）。
- **Prefill（计算受限）**：算力还是走 FP16 Tensor Core 没翻倍，反而多了反量化指令开销 → **Prefill 几乎不加速甚至略慢**。

### 2.2 W8A8（FP8 权重 + FP8 激活，如 H100 / Blackwell 原生支持）

```text
HBM 读取 FP8 权重 & FP8 激活 (体积减半) ──▶ 直接进 FP8 Tensor Core (峰值算力翻倍!)
```

- **双赢**：H100 的 FP8 Tensor Core 峰值算力（1979 TFLOPS）是 FP16（989 TFLOPS）的 **2 倍**！因此 **Prefill（计算受限）和 Decode（访存受限）都能直接吃到接近 2x 的加速**，且精度损失远小于 INT8（浮点动态范围更宽，抗离群值强）。

## 3. W4A16 vs FP8 (W8A8) 选型对比

| 格式 | 显存压缩 | Prefill 收益（Compute Bound） | Decode 收益（Memory Bound） | 硬件要求与常见方案 |
| :--- | :--- | :--- | :--- | :--- |
| **W4A16 (INT4)** | **4x**（最省卡） | ❌ 无（反量化甚至略降） | **极大（~3x）** | 通用（A100/4090/H100 均可，Marlin Kernel） |
| **W8A8 (FP8)** | **2x** | **极大（~1.8x）** | **显著（~1.8x）** | 需 Hopper(H100)/Ada/Blackwell 原生 FP8 Tensor Core |

## 4. 合上笔记自测

- [ ] 为什么 W4A16 在小 Batch Decode 上加速巨大，但 Batch 增大到 Compute Bound 之后收益就消失了？
- [ ] 同样是 8-bit，为什么 Hopper/Blackwell 架构上工业界普遍用 **FP8** 替代了早期的 **INT8 SmoothQuant**？

[返回专题目录](README.md) · [上一篇：量化基础：数学映射、分组粒度与离群值治理](00-Quantization-Fundamentals.md) · [下一篇：FP8 KV Cache 收益与权衡](02-FP8-KV-Cache-Math.md)
