---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 03-roofline-and-math
done: false
---

# 02 · FLOPs、算术强度与 Roofline 模型

> **这一篇学完要搞懂：** 怎么用 Roofline 模型和算术强度公式，从数学上铁板钉钉地证明「Prefill 是计算受限、Decode 是访存受限」，并算出 Decode 从访存受限转为计算受限的临界 Batch Size。

## 1. 先看一个具体问题

H100 的 FP16 算力高达 **989 TFLOPS**，但跑单并发（Batch = 1）Decode 时，GPU 利用率明明显示很高，吞吐却只有每秒几十个 token——算力连 1% 都没用上，瓶颈到底卡在哪？

## 2. 它是怎么工作的？

### 2.1 两个核心定义

1. **算术强度（Arithmetic Intensity, AI）**：每从 HBM 搬运 1 字节数据，能执行多少次浮点运算：
   $$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}\quad (\text{FLOPs/Byte})$$
2. **硬件 Roofline 拐点（Ridge Point）**：GPU 峰值算力除以 HBM 带宽：
   $$\text{Ridge Point} = \frac{\text{Peak FLOPS}}{\text{HBM Bandwidth}}$$
   - 以 **H100 SXM（FP16 989 TFLOPS，HBM3 3.35 TB/s）** 为例：$\text{Ridge Point} \approx \frac{989}{3.35} \approx \mathbf{295\text{ FLOPs/Byte}}$。

```text
性能 (TFLOPS)
  ▲
  │               ┌────────────────── 峰值算力上限 (Compute Bound 区)
  │             ╱
  │           ╱   斜率 = HBM 带宽 (Memory Bound 区)
  │         ╱
  └───────┴───────┴──────────────────▶ 算术强度 (FLOPs/Byte)
       Decode    拐点 (~295)   Prefill
```

### 2.2 手算一次线性层（覆盖模型绝大部分计算）

对于参数量为 $P$（FP16，每参数 2 B）的模型，前向处理 $B$ 个 Token（不计长上下文 Attention 二次项）：
- **计算量**：每个参数做 1 次乘加（2 FLOPs）→ $\text{FLOPs} \approx \mathbf{2 \cdot P \cdot B}$。
- **访存量**：必须把权重从 HBM 读一遍 → $\text{Bytes} \approx \mathbf{2 \cdot P}$（激活相对权重可忽略）。
- **算术强度**：
  $$\text{AI} = \frac{2 \cdot P \cdot B}{2 \cdot P} = \mathbf{B}\quad (\text{FLOPs/Byte})$$

### 2.3 一眼看穿 Prefill vs Decode

| 阶段 | 单次处理的 Token 数 $B$ | 算术强度 $\text{AI}$ | 对比 H100 拐点（295） | 瓶颈本质 | 提速手段 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prefill** | 整条 Prompt（如 512~4096） | $512 \sim 4096 \gg 295$ | 远高于拐点 | **Compute Bound（计算受限）** | FP8 Tensor Core、FlashAttention、多卡 TP |
| **Decode（B=1）** | 仅 1 个新 Token | $1 \ll 295$ | 远低于拐点 | **Memory Bound（访存受限）** | **增大 Batch（Continuous Batching）、W4A16 减权重体积、投机采样** |

> **关键推论**：
> 1. 仅看权重读取，FP16 Decode 要攒到 **Batch ≈ 295** 左右才能把 H100 算力打满；
> 2. 换成 **W4A16（每参数 0.5 B）** 后，访存降为 $0.5 P$，算术强度直接翻 4 倍变成 **$4B$**，Decode 理论提速近 4 倍！
> 3. **理论单请求极限 Decode 速度（TPOT 下限）**：$\text{TPOT}_{\min} \ge \frac{\text{Model Bytes} + \text{KV Bytes}}{\text{HBM Bandwidth}}$。

## 3. 合上笔记自测

- [ ] 为什么单条请求 Decode 阶段的极限 token 生成速度，基本等于「HBM 带宽 ÷ 模型权重总字节数」？
- [ ] 在 H100（拐点 ~295）上，为什么把模型权重量化为 W4A16 能显著加速 Decode，却几乎不加速大 Prompt 的 Prefill？
- [ ] Continuous Batching 和投机采样（Speculative Decoding）在 Roofline 图上本质都是把 Decode 点往哪个方向移动？
