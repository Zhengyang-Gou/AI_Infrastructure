---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 02-advanced-architectures
done: false
---

# 02 · MLA（Multi-Head Latent Attention）与矩阵吸收

> **这一篇学完要搞懂：** DeepSeek **MLA** 如何把 KV Cache 压到 MHA 的 **1/57**，以及工程最核心的两个问题：**为什么必须同时吸收 $W^{UK}$ 和 $W^{UV}$？为什么 Prefill 不吸收而 Decode 必须吸收？**

## 1. 先算一笔真实账（DeepSeek-V3 维度下的显存危机）

DeepSeek-V3 有 $L = 61$ 层、$n_h = 128$ 个 Head、每头维度 $d_h = 128$（BF16，每元素 2 字节）：
- **MHA**：每 Token KV = $2 \times 61 \times 128 \times 128 \times 2\text{ B} = \mathbf{4.0\text{ MB}}$。单条 32K 上下文就要 **128 GB**，单张 80GB H100 连 1 条请求都塞不下！
- **GQA（$n_{kv}=8$）**：每 Token KV = **256 KB**，显存降 16 倍，但硬砍 KV 头数会损失部分建模能力。
- **DeepSeek MLA**：保留全部 128 个独立 Head 的表达力，每 Token KV 仅需 **$61 \times (512 + 64) \times 2\text{ B} = \mathbf{68.6\text{ KB}}$**（约 MHA 的 **1/57**、GQA-8 的 **1/3.7**），甚至比单头 MQA 更省！

## 2. 核心架构（代入 DeepSeek-V3 真实维度）

固定配置：$d = 7168$、$n_h = 128$、NoPE 头宽 $d_h^C = 128$、RoPE 头宽 $d_h^R = 64$、KV 潜维 $d_c = 512$、Q 潜维 $d_c' = 1536$。

```text
隐藏状态 h_t [7168]
  ├──(KV 下投影 W^DKV)──▶ 潜向量 c_t^{KV} [512]  ◀══════ 【写入 KV Cache！仅 512 维】
  │                         ├──(上投影 W^UK)──▶ K_t^C [128, 128]  (NoPE 内容键)
  │                         └──(上投影 W^UV)──▶ V_t^C [128, 128]  (内容值)
  │
  ├──(共享 RoPE 键 W^KR)─▶ RoPE ──▶ k_t^R [1, 64] ◀══════ 【写入 KV Cache！仅 1 个头 64 维】
  │
  └──(Query 压缩再上投影)─▶ 拼接 [q_t^C (128×128) ; RoPE(q_t^R) (128×64)] = q_t [128, 192]
```

**核心亮点**：KV Cache 里不存庞大的 $K_t^C, V_t^C$，只存极小的拼接向量 **$[c_t^{KV} ; k_t^R] \in \mathbb{R}^{576}$**（全部 128 个 Query Head 共享这 1 份 576 维向量）。

## 3. MLA 推理灵魂：双矩阵吸收（$W^{UK}$ + $W^{UV}$）

### 3.1 不吸收在 Decode 阶段的灾难

上下文长度 $T = 16384$，Decode 来 1 个新 Token。如果把全部历史 $c_{1..T}^{KV}$ `[T, 512]` 乘 $W^{UK}, W^{UV}$ 还原出 $K^C, V^C$ `[T, 128, 128]`，仅单层就要凭空膨胀 **32 倍**、物化 **1 GB 临时显存**，HBM 带宽瞬间打爆！

### 3.2 双矩阵吸收一步步维度推演

把 $K_{j,i}^C = W_i^{UK} c_j^{KV}$ 和 $V_{j,i}^C = W_i^{UV} c_j^{KV}$ 代入 Attention，一前一后把两个上投影矩阵分别吸走：

1. **前吸收 $W^{UK}$ 进 Query（只对 1 个新 Token 算！）**：
   $$(q_{t,i}^C)^T (W_i^{UK} c_j^{KV}) = \underbrace{\big((W_i^{UK})^T q_{t,i}^C\big)^T}_{\tilde{q}_{t,i}^C} c_j^{KV}$$
   - **形状变换**：$q_t^C$ `[128, 128]` $\times$ $(W^{UK})^T$ `[128, 128, 512]` $\to$ **$\tilde{q}_t^C$ `[128, 512]`**。
   - 拼接解耦 RoPE 后 $\tilde{q}_t = [\tilde{q}_t^C ; q_t^R]$ `[128, 576]`，直接点乘缓存 `[1, T, 576]`——**彻底等价于 `n_q=128, n_kv=1, head_dim=576` 的超宽 MQA**，全历史缓存只需从 HBM 读 1 遍！

2. **Attention 加权求和直接作用在潜向量 $c_j^{KV}$ 上**：
   $$u_{t,i} = \sum_{j=1}^{T} p_{ij} \, c_j^{KV} \in \mathbb{R}^{512} \quad \Longrightarrow \quad u_t \in [128, 512]$$

3. **后吸收 $W^{UV}$ 到输出投影侧（只对 1 个输出向量算！）**：
   $$o_t = \sum_{i=1}^{128} W_i^O \big( W_i^{UV} u_{t,i} \big)$$
   - **形状变换**：$u_t$ `[128, 512]` $\times$ $W^{UV}$ `[128, 512, 128]` $\to$ `[128, 128]`，拼平再乘 $W^O$ `[16384, 7168]` $\to$ `[7168]`。全程**从未物化过 $V_j^C$**！

### 3.3 代数反例：为什么必须“解耦 RoPE”？

若直接对 $K_j^C = W^{UK} c_j^{KV}$ 施加 RoPE（见 [01 · RoPE](01-RoPE.md)），点积变成 $(q_t^C)^T \, R_{t - j} \, W^{UK} \, c_j^{KV}$：中间夹着**依赖历史位置 $j$ 的旋转矩阵 $R_{t-j}$**，$W^{UK}$ 无法跨过 $R_{t-j}$ 挪到左边与 $q_t^C$ 合并，矩阵吸收瞬间失效！因此必须拆出极小的 64 维单头 $k_t^R$ 独立承载 RoPE。

## 4. 工业权衡：为什么 Prefill 不吸收，Decode 才吸收？

| 阶段 | 执行路径 | Attention `head_dim` | 背后 Roofline 权衡 |
| :--- | :--- | :--- | :--- |
| **Prefill（Compute Bound）** | **不吸收（展开 $K^C, V^C$）** | `192`（128+64） | 吸收会让 Attention `head_dim` 从 192 暴涨到 576（**Attention FLOPs 翻 3 倍**）；不吸收时 $W^{UK}/W^{UV}$ 是高效大 GEMM，且直接复用标准 FlashAttention |
| **Decode（Memory Bound）** | **吸收（MQA 模式）** | `576`（512+64） | 吸收后每个历史 Token 仅读 1 份 576 维潜向量，HBM 带宽最小，配合 **FlashMLA**（`n_q=128, n_kv=1`）吃满带宽 |

> **本仓库源码锚点**：见 [repos/vllm/vllm/model_executor/layers/mla.py](../../../repos/vllm/vllm/model_executor/layers/mla.py) 与 [repos/vllm/vllm/v1/attention/ops/flashmla.py](../../../repos/vllm/vllm/v1/attention/ops/flashmla.py) 对 Prefill（非吸收）与 Decode（吸收 + FlashMLA）双路径的分发实现。

## 5. 合上笔记自测

- [ ] 请在白板上写出 $W^{UK}$ 前吸收与 $W^{UV}$ 后吸收的代数推导及每步张量维度。
- [ ] 为什么 MLA 必须把 RoPE 单独拆成一个 64 维解耦通道？如果直接加在 $K^C$ 上会怎样？
- [ ] 为什么 Prefill 阶段通常不做矩阵吸收，而 Decode 阶段必须做？
