---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 03-roofline-and-math
done: true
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
> 3. **FP8 的 Roofline 拐点变化**：H100 FP8 Tensor Core 算力翻倍（~1979 TFLOPS）而 HBM 带宽不变 → **硬件拐点翻倍至 ~590**；同时每参数降为 1 B 使线性层 $\text{AI} = 2B$，两者抵消后打满算力的临界 Batch 依然约 **295**，但满载吞吐直接翻倍！
> 4. **多并发 Decode 的延迟下限（TPOT 下限）**：权重只读 1 遍，但每个请求的 KV 独立、必须读 $B$ 遍：
>    $$\text{TPOT}_{\min}(B) \ge \frac{\text{Model Bytes} + B \times \text{KV Bytes}_{\text{per req}}}{\text{HBM Bandwidth}}$$
>    当 Batch 大且上下文长时，**$B \times \text{KV Bytes}$ 会反超模型权重**，成为 Decode 真正的带宽大头。

### 2.4 Attention 与 MoE 的 Roofline（为什么增大 Batch 救不了 MHA，MoE 又为何更吃 Batch？）

线性层权重可以在 Batch 间共享（所以 $\text{AI}=B$），但 **Attention 的 KV** 与 **MoE 的稀疏专家** 会打破这个规律：

1. **Decode Attention 的算术强度（增大 Batch 无效！）**：
   - 每条请求的 KV 互相独立，Batch 翻倍时计算量与 KV 读量同比例翻倍，**算术强度与 Batch 无关**，只取决于每份 KV 被多少个 Q Head 复用（以 FP16 为例，每元素 2 B，单次 $QK^T + PV$ 共 4 FLOPs）：
     - **MHA**：1 个 Q 读 1 份 K/V → $\text{AI} \approx \mathbf{1\text{ FLOPs/Byte}}$（哪怕 $B=512$ 仍死死卡在 Memory Bound）；
     - **GQA（分组比 $g = n_q / n_{kv}$）**：1 份 KV 被 $g$ 个 Q 复用 → $\text{AI} \approx \mathbf{g}$（如 $g=4\sim 8$）；
     - **MLA（矩阵吸收后）**：1 份压缩潜向量 $c_t^{KV}$ 被全部 $n_q$ 个 Head（如 128 个）共享 → $\text{AI}$ 跃升至几十～上百量级，这正是 MLA 加速 Decode Attention 的数学本质。
2. **Prefill 长上下文二次项拐点**：
   - 线性层计算量 $\approx 2 \cdot P \cdot S$（随 $S$ 线性增长），而 Causal Self-Attention（跳过上三角 Mask 减半）总计算量 $\approx 2 \cdot L \cdot S^2 \cdot H$（随 $S^2$ 增长）。
   - 当上下文拉长到数万 Token（如 8B 模型 $S > 16\text{K}\sim 32\text{K}$）时，**Attention 二次项会反超线性层成为 Prefill 的绝对算力主导**。
3. **MoE FFN 的 Decode 算术强度骤降**：
   - 总专家数 $E$、每 Token 激活 Top-$K$ 时，单步全局 Batch = $B$ 共产生 $B \cdot K$ 次专家命中，平均每个专家仅分到 **$B_{\text{eff}} = \frac{B \cdot K}{E}$** 个 Token，因此 FP16 下：
     $$\text{AI}_{\text{MoE-FFN}} \approx \frac{B \cdot K}{E}$$
   - 以 DeepSeek-V3（256 选 8）为例，$\text{AI}$ 跌到 Dense 的 **1/32**——单机小 Batch 极度 Memory Bound，想要打满算力必须凑出数千级全局 Batch，这从数学上解释了大规模 MoE Decode 为什么必须采用 **DP Attention + 大 EP**。

### 2.5 白板实战：从公式直接算出 TTFT / TPOT（毫秒）

工程估算时需乘以实际硬件效率折扣（Prefill 看 **MFU ≈ 40%–60%**，Decode 看 **MBU ≈ 60%–80%**）：

$$\text{TTFT} \approx \frac{2 \cdot P \cdot S}{\text{Peak FLOPS} \times \text{MFU}}, \qquad \text{TPOT}(B) \approx \frac{\text{Weight Bytes} + B \cdot \text{KV Bytes}}{\text{HBM BW} \times \text{MBU}}$$

**现场代入：单张 H100 SXM（FP16 989 TFLOPS，HBM3 3.35 TB/s）跑 Llama-3-8B（FP16 权重 16 GB，GQA 单 Token KV 128 KB）**：
- **Prefill（$S=2048$）**：$\text{FLOPs} \approx 2 \times 8\text{B} \times 2048 \approx 32.8\text{ TFLOPs}$ → 理论极限 `33 ms`，按 `MFU = 50%` 估算 **TTFT ≈ 66 ms**。
- **Decode（$B=1$，短上下文）**：主要读 `16 GB` 权重 → 理论极限 $16 / 3350 \approx 4.8\text{ ms}$，按 `MBU = 70%` 估算 **TPOT ≈ 6.8 ms**（约 `147 tok/s`）。
- **Decode（$B=64, S=4096$）**：权重 `16 GB`，但 64 条请求的 KV 高达 $64 \times 4096 \times 128\text{ KB} = \mathbf{32\text{ GB}}$（**已是权重的 2 倍！**），总读量 `48 GB` → 理论 `14.3 ms`，按 `MBU = 70%` 估算 **TPOT ≈ 20.5 ms**，整卡输出吞吐 $\approx 64 / 0.0205 \approx \mathbf{3120\text{ tok/s}}$。

### 2.6 浮点精度基础：FP32 / FP16 / BF16 / FP8 为什么这么选？

手算 FLOPs 与访存字节数时，不同浮点格式的**位宽分配（符号位 + 指数位 + 尾数位）**直接决定动态范围、显存带宽和硬件峰值算力：

| 格式 | 字节 | 位宽（符号/指数/尾数） | 动态范围（最大值） | 推理工程定位 |
| :--- | ---: | :--- | :--- | :--- |
| **FP32** | 4 B | `1 / 8 / 23` | $\sim 3.4 \times 10^{38}$ | 算子内部**高精度累加**（RMSNorm、Softmax、RoPE、Sampler Logits） |
| **FP16** | 2 B | `1 / 5 / 10` | **仅 `65,504`** | 精度高但指数位窄，极易溢出成 `inf`/`NaN` |
| **BF16** | 2 B | `1 / 8 / 7` | $\sim 3.4 \times 10^{38}$ | **现代大模型默认权重/激活格式**：与 FP32 同动态范围，不溢且省一半显存 |
| **FP8 (E4M3)** | 1 B | `1 / 4 / 3` | `448`（需配 Scale） | Hopper/Blackwell Tensor Core 峰值算力翻倍（~1979 TFLOPS），访存再减半 |

- **为什么默认选 BF16 而非 FP16**：大模型深层残差和激活离群值（Outliers）很容易突破 `65,504`，FP16 一碰就出 `NaN`；BF16 牺牲了 3 bit 尾数小数精度，换来和 FP32 一样的 8 bit 指数范围，数值稳健得多。
- **为什么 BF16/FP16 模型内部仍要局部升 FP32**：`RMSNorm` 的平方和、`Softmax` 的指数累加、以及 `Sampler` 词表级惩罚与温度缩放对舍入误差高度敏感，因此工程上会在 SRAM/寄存器内升到 FP32 算完再转回低精度写回 HBM（几乎不增加 HBM 带宽开销）。

## 3. 合上笔记自测

- [ ] 为什么单条请求 Decode 阶段的极限 token 生成速度，基本等于「HBM 带宽 ÷ 模型权重总字节数」？当 Batch 很大且上下文很长时，公式里哪一项会反超模型权重？
- [ ] 在 H100（拐点 ~295）上，为什么把模型权重量化为 W4A16 能显著加速 Decode，却几乎不加速大 Prompt 的 Prefill？
- [ ] 为什么增大 Batch Size 可以把线性层推过 Roofline 拐点，却救不了 MHA 的 Decode Attention？GQA 和 MLA 分别是怎么把 Decode Attention 的算术强度拉上去的？
- [ ] 用 $\text{AI}_{\text{MoE-FFN}} \approx \frac{B \cdot K}{E}$ 解释：为什么 256 选 8 的 MoE 在小 Batch Decode 下极度 Memory Bound？
- [ ] Continuous Batching 和投机采样（Speculative Decoding）在 Roofline 图上本质都是把 Decode 点往哪个方向移动？
- [ ] 为什么现代大模型普遍默认用 BF16 而不是 FP16，但 RMSNorm、Softmax 与采样器内部依然要转成 FP32 计算？
