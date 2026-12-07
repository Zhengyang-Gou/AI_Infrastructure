---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 03-roofline-and-math
done: false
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

## 4. 合上笔记自测

- [ ] 给定模型配置 $L=32, n_{kv}=8, d_{\text{head}}=128$，BF16 精度下 1 条 8K 上下文的请求占多少 MB KV Cache？
- [ ] 为什么推理时不像训练那样要算优化器状态（AdamW）和梯度显存？
