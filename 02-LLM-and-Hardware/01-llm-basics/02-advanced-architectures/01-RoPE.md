---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 02-advanced-architectures
done: true
---

# 01 · RoPE 旋转位置编码与推理工程细节

> **这一篇学完要搞懂：** RoPE 怎么用 2D 旋转矩阵把绝对位置自动变成相对位置差、长上下文外推（NTK / YaRN）的直觉，以及推理引擎里必须守住的 3 个 RoPE 工程红线。

## 1. 先看一个具体问题

Self-Attention 本身对输入顺序不敏感（把“猫吃鱼”打乱成“鱼吃猫”，点积集合完全一样）。早期做法是把绝对位置向量加到 Embedding 上，但推理时一旦上下文长度超过训练长度（例如 4K 扩到 32K），模型直接胡言乱语。现代大模型（Llama / Qwen / DeepSeek）几乎全部采用 **RoPE（Rotary Position Embedding）**。

## 2. 它是怎么工作的？（几何直觉 + 代数性质）

把维度为 $d$ 的 Query/Key 向量按每 2 维配成一对 $(x_{2i}, x_{2i+1})$，共 $d/2$ 组平面向量。第 $i$ 组拥有不同的旋转角频率 $\theta_i = \text{base}^{-2i/d}$（低维高频感知近距离词序，高维低频感知远距离段落）：

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

记整体分块旋转矩阵为 $R_m$（正交矩阵，满足 $R_m^T R_n = R_{n-m}$）。于是位置 $m$ 的 Query 和位置 $n$ 的 Key 做点积时：

$$(R_m q_m)^T (R_n k_n) = q_m^T (R_m^T R_n) k_n = q_m^T R_{n - m} k_n$$

- **结果天然只依赖相对距离 $(n - m)$**，且不改写 Value（只作用于 Q、K）。
- **长上下文外推（PI / NTK / YaRN）与 NoPE 交错**：
  - 增大 RoPE 基底 `base`（如 Llama-3 从 `10,000` 扩到 `500,000`）相当于拉慢旋转角速度，让模型在更长位置上不发生“转圈相位混叠”；
  - **YaRN** 对高频维（管局部语法）少缩放、对低频维（管全局长距）多缩放，外推精度损失最小；
  - **NoPE 交错（如 Llama 4 iRoPE）**：部分全局 Attention 层干脆**不加位置编码（NoPE）**，只靠因果掩码隐式感知顺序，配合其余层的 RoPE 滑窗注意力，进一步提升超长上下文泛化能力。

## 3. 推理引擎里最容易踩的 4 个 RoPE 工程坑

1. **KV Cache 存的是施加 RoPE 之后的 K**：历史 Token 的位置 $n$ 永不改变，因此 Prefill/Decode 算完 $K$ 后立刻做 RoPE 再写入 KV Cache；后续复用直接点积即可，不必重复旋转。
2. **Decode 时必须传真实全局 `position_id`**：Decode 每步只输入 `[B, 1]` 个新 Token，绝对不能因为输入长度是 1 就把位置传成 `0`（否则新 Token 全挤在位置 0 上语义瞬间崩坏）。
3. **Prefix Cache 复用要求“位置严格一致”**：因为缓存里的 K 已经烤进了绝对位置 $0 \dots k-1$ 的旋转角，**同一段文本只有在位于 Prompt 相同起始偏移（即共享前缀）时才能直接复用 KV**；如果同一段文档出现在 Prompt 中间不同位置（偏移变了），直接复用 KV 会导致位置编码错位（需要重算或重旋转）。
4. **两种内存配对布局（Interleaved vs `rotate_half`）切勿混用**：
   - **奇偶交错（GPT-J / 原论文 / DeepSeek）**：把相邻元素 `(x[2i], x[2i+1])` 配成一对做 2D 旋转；
   - **前后半区配对（GPT-NeoX / Llama / Qwen / HuggingFace 主流）**：把 `(x[i], x[i + d/2])` 配成一对做旋转（`rotate_half`）。
   - 两者在数学上完全等价（仅差一个 $W_q, W_k$ 输出通道的置换），但在手写 Triton/CUDA 融合 Kernel 或做权重格式转换时，一旦把 `is_neox_style` 配反，输出会静默变成乱码。

> **延伸衔接**：正因为 $R_{n-m}$ 死死夹在 $q_m$ 和 $k_n$ 中间，直接对低秩压缩的 K 做 RoPE 会彻底破坏矩阵结合律——这就是 [02 · MLA](02-MLA.md) 必须设计「解耦 RoPE」的原因。

## 4. 最小代码：两种 RoPE 布局的向量化实现（无显式矩阵乘）

```python
import torch

def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 奇偶交错布局（原论文 / DeepSeek）：x: [B, n_heads, S, d], cos/sin: [1, 1, S, d//2]
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd  = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

def apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 前后半区布局（Llama / Qwen / HF 主流）：x: [B, n_heads, S, d], cos/sin: [1, 1, S, d//2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
```

## 5. 合上笔记自测

- [x] 为什么 $(R_m q_m)^T (R_n k_n)$ 只依赖相对位置 $(n-m)$？这要求 $R_m$ 满足什么矩阵性质？
- [x] 为什么 Prefix Cache 可以直接复用“开头相同”的前缀块，却不能直接拿去复用“出现在不同偏移位置”的中间重复文档？
- [x] 奇偶交错（Interleaved）和前后半区（NeoX / `rotate_half`）两种 RoPE 实现有什么区别？为什么两者数学等价却不能在推理引擎里混用？
- [x] vLLM / SGLang 为什么通常提前把 `cos/sin` 表预计算常驻在 GPU 显存里，推理时只按 `position_ids` 查表？
