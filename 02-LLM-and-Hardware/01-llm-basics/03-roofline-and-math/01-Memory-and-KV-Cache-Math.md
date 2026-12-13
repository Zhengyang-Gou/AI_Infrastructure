---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 03-roofline-and-math
done: true
---

# 01 · 显存占用与 KV Cache 体积手算

> **这一篇学完要搞懂：** 面试官给你一个模型参数（如 Llama-3-8B / 70B）和显卡显存（如 80GB H100），如何在 1 分钟内脱口算出模型占多少显存、能扛多少并发请求。

## 1. 先看一个具体问题

面试高频题：“一台单卡 80GB 显存跑 **Llama-3-70B（FP16）** 行不行？换成 **W4A16（INT4）** 后，单请求上下文 4K tokens，最多能同时并发多少条请求？”

## 2. 核心手算公式（必须背熟）

推理阶段显存总占用 $\approx$ **模型权重 + KV Cache + 少量激活值/CUDA Graph 缓冲（约预留 10%）**。

### 2.1 模型权重显存
$$\text{Weight Memory} = N_{\text{params}} \times \text{Bytes}_{\text{dtype}}$$
- FP16/BF16：每参数 **2 B**（70B 约 **140 GB** → 单卡 80GB 绝对装不下！）
- FP8 / INT8：每参数 **1 B**（70B 约 **70 GB**）
- INT4 (W4A16)：每参数 **0.5 B**（70B 约 **35 GB**，外加少量 scale 开销约 38~40 GB）
- **MoE 模型显存看总参 $P_{\text{total}}$（而非激活参）**：以 DeepSeek-V3（671B 总参、37B 激活，FP8）为例，仅权重就需要 **~671 GB**，单机 8×80GB H100（总显存 640 GB）都装不下，至少需要 8×141GB H200 或 2 机 16×H100 才放得下。

### 2.2 KV Cache 体积（GQA / MHA 通用）
每个 Token 在全部 $L$ 层占用的 KV 字节数：
$$\text{KV per Token} = 2 \times L \times n_{kv} \times d_{\text{head}} \times \text{Bytes}_{kv}$$
- 系数 `2`：代表 Key 和 Value 两份。
- $L$：Transformer 层数；$n_{kv}$：KV 头数（MHA 时等于 $n_q$，GQA 时远小于 $n_q$）；$d_{\text{head}}$：单头维度（通常 128）。

### 2.3 现场手推：Llama-3-70B（$L=80, n_{kv}=8, d_{\text{head}}=128$, BF16 KV）
1. 单 Token KV：$2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327,680\text{ B} = \mathbf{320\text{ KB}}$。
2. 单条 4K 上下文请求：$4096 \times 320\text{ KB} \approx \mathbf{1.25\text{ GB}}$。
3. 80GB 卡跑 W4A16（权重 ~38GB，框架/激活预留 ~7GB），留给 KV 池约 **35 GB**：
   $$\text{最大并发请求数} \approx \frac{35\text{ GB}}{1.25\text{ GB}} = \mathbf{28\text{ 条}}$$
   如果再开启 **FP8 KV Cache**（$\text{Bytes}_{kv}=1$），单请求降到 0.625 GB，并发立刻翻倍到 **56 条**！

## 3. MLA 的 KV 体积公式
$$\text{KV}_{\text{MLA}}\text{ per Token} = L \times (d_c + d_R) \times \text{Bytes}_{kv}$$
以 DeepSeek-V3（$L=61, d_c=512, d_R=64$, BF16）为例：每 Token 仅 $61 \times 576 \times 2\text{ B} \approx \mathbf{68.6\text{ KB}}$，不到传统 MHA 的 1/20。

## 4. 工程显存避坑：激活峰值与 GQA + TP 切分陷阱

1. **推理期“预留 10%”到底吃在哪里？**
   - **长 Prefill 瞬时激活峰值**：MLP 中间层 `[T, I]` 与未切片的大词表 Logits `[T, V]`（如 $T=4096, V=152\text{K}$ 全算 FP16 就吃 `1.2 GiB`）；因此调大 `max_num_batched_tokens` 会拉高启动期 `profile_run` 的激活峰值，直接挤占可用 KV 块数。
   - **CUDA Graph 静态显存池 + 显存碎片**：多档 Batch Size 捕获的图缓冲、cuBLAS/FlashAttention workspace 及 PyTorch Caching Allocator 预留块。
2. **多卡 TP 切分下的 GQA 经典坑**：
   - 权重按 $1 / \text{TP}$ 均摊到每张卡；
   - 单卡 KV Cache 却按 **$1 / \min(\text{TP}, n_{kv})$** 切分！一旦 **$\text{TP} > n_{kv}$**（例如 Llama-3-70B 只有 $n_{kv}=8$ 个 KV Head，却硬开 $\text{TP}=16$），KV Head 已经切不动、只能跨卡复制，此时**单卡 KV 显存不再随 TP 翻倍而减半**（反而是开 DP 或减小 TP 配合 DP 更划算）。

## 5. 合上笔记自测

- [x] 给定模型配置 $L=32, n_{kv}=8, d_{\text{head}}=128$，BF16 精度下 1 条 8K 上下文的请求占多少 MB KV Cache？
- [x] 为什么推理时不像训练那样要算优化器状态（AdamW）和梯度显存？
- [x] Llama-3-70B（$n_{kv}=8$）从 TP=8 扩到 TP=16 时，单卡权重显存和单卡 KV Cache 显存分别是怎么变化的？
