---
module: 03-Kernels-and-Optimization
submodule: 01-attention-kernels
topic: 01-attention-kernels
done: false
---

# 00 · Online Softmax 与分块归约

> **这一篇学完要搞懂：** 如何不用提前扫描全量序列求全局最大值，就能一块一块流式更新出数学完全精确的 Softmax 与 Attention 输出——这是 FlashAttention 和 FlashDecoding 的共同数学基石。

## 1. 先看一个具体问题

普通 Stable Softmax 为防 $e^{x_i}$ 溢出，必须先减去全局最大值 $m = \max_j x_j$：
$$\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$$
这导致传统写法需要把整条序列从 HBM **扫描多趟**（第 1 趟求 `max`、第 2 趟求 `sum(exp)`、第 3 趟算除法乘 `V`）。当序列长达数万、片上 SRAM 装不下整行分数时，能不能**边分块读、边修正旧结果，一趟算完**？

## 2. 它是怎么工作的？（从 1D 递推到分块 Online Attention）

### 2.1 Block-wise Online Softmax（动态修正基准值）

假设旧块已经算出了统计量 $(m_{\text{old}}, l_{\text{old}})$，新来一块 $B$ 的局部统计量为：
$$m_{\text{blk}} = \max_{j \in B} x_j, \qquad l_{\text{blk}} = \sum_{j \in B} e^{x_j - m_{\text{blk}}}$$

两块合并时，新的全局最大值为 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}})$。只需给旧分母和新分母各自乘一个**指数修正系数**，就能把它们无缝换算到同一基准 $m_{\text{new}}$ 下：
$$\alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad \beta = e^{m_{\text{blk}} - m_{\text{new}}}$$
$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \beta \cdot l_{\text{blk}}$$

### 2.2 顺手带上分子：Block-wise Online Attention

Attention 输出本质是 $\boldsymbol{o} = \frac{\sum_j e^{s_j - m} \boldsymbol{v}_j}{\sum_j e^{s_j - m}} = \frac{\boldsymbol{n}}{l}$。每扫过一块 $(K_{\text{blk}}, V_{\text{blk}})$，只需同时维护三个状态 **$(m, l, \boldsymbol{n})$**：

```text
当前块:  s_blk = q @ K_blk^T / √d   ─▶  m_blk = max(s_blk)
         p_blk = exp(s_blk - m_blk) ─▶  l_blk = sum(p_blk),   n_blk = p_blk @ V_blk

合并旧状态 (m, l, n):
         m_new = max(m, m_blk)
         alpha = exp(m - m_new),    beta = exp(m_blk - m_new)
         l_new = alpha * l + beta * l_blk
         n_new = alpha * n + beta * n_blk
扫完所有块后统一除一次:  o = n / l
```

## 3. 三种 Softmax 写法对比

| 方式 | HBM 扫描趟数 | 能否分块驻留 SRAM | 数值稳定性 |
| :--- | :--- | :--- | :--- |
| **Naive Softmax** | 2 趟 | 不能 | ❌ 大 logit 直接 `exp` 溢出成 `inf` |
| **Safe Softmax** | 3 趟（max → sum → div） | 整行装不下 SRAM 时必回写 HBM | ✅ 稳定 |
| **Online Softmax** | **可与 $QK^T$、$PV$ 融成 1 趟** | ✅ 天然支持分块 Tiling 与跨 SM 合并 | ✅ 精确等价、完全稳定 |

## 4. 最小代码：单 Query 分块 Online Attention（PyTorch）

```python
import math, torch

def online_attention_blockwise(q, K, V, block_size: int):
    # q: [d], K: [N, d], V: [N, dv]
    d, N, dv = q.shape[0], K.shape[0], V.shape[1]
    m = torch.tensor(float("-inf"), dtype=q.dtype, device=q.device)
    l = torch.tensor(0.0, dtype=q.dtype, device=q.device)
    n = torch.zeros(dv, dtype=q.dtype, device=q.device)

    for start in range(0, N, block_size):
        K_blk, V_blk = K[start:start + block_size], V[start:start + block_size]
        scores = (K_blk @ q) / math.sqrt(d)       # [B]
        m_blk = torch.max(scores)
        p_blk = torch.exp(scores - m_blk)         # [B]
        l_blk = torch.sum(p_blk)
        n_blk = p_blk @ V_blk                     # [dv]

        m_new = torch.maximum(m, m_blk)
        alpha, beta = torch.exp(m - m_new), torch.exp(m_blk - m_new)
        l = alpha * l + beta * l_blk
        n = alpha * n + beta * n_blk
        m = m_new

    return n / l
```

## 5. 合上笔记自测

- [ ] 为什么在合并旧状态与新块时，给 $l_{\text{old}}$ 乘 $e^{m_{\text{old}} - m_{\text{new}}}$ 不会造成数值溢出？（提示：$m_{\text{old}} - m_{\text{new}} \le 0$，指数恒 $\le 1$）
- [ ] 如果两台 SM 分别算出了前半段和后半段 KV 的局部 `(m_1, l_1, n_1)` 与 `(m_2, l_2, n_2)`，怎么把它们精确合并？（这就是 FlashDecoding 的归约步）
