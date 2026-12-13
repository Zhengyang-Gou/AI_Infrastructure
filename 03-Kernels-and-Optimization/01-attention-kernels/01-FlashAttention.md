---
module: 03-Kernels-and-Optimization
submodule: 01-attention-kernels
topic: 01-attention-kernels
done: false
---

# 01 · FlashAttention 分块计算与 IO 优化

> **这一篇学完要搞懂：** 标准 Attention 为什么慢在 $N^2$ 中间矩阵的 HBM 读写上、FlashAttention 怎么用 **Tiling + Online Softmax** 把 HBM IO 降维打击，以及 FA1 到 FA2/FA3 的演进主线。

## 1. 先看一个具体问题

标准 Attention 计算 $S = QK^T/\sqrt{d}$、$P = \text{softmax}(S)$、$O = PV$，其中 $Q,K,V \in \mathbb{R}^{N \times d}$，但中间矩阵 $S, P \in \mathbb{R}^{N \times N}$：

- 设 $N = 4096, d = 64$（FP16）：$Q$ 仅 0.5MB，而 $S$ 和 $P$ 单 Head 就高达 **32MB**（32 Head 就是 1GB）！
- 传统实现按 3 个独立 Kernel 执行：`写 S → 读 S 写 P → 读 P 写 O`，光中间矩阵就在 HBM 来回搬运 **$4N^2$** 级别的数据——**FlashAttention 不是近似算法，也没少算 FLOPs，它通过“少搬数据（IO-Aware）”实现数倍加速！**

## 2. 它是怎么工作的？（Tiling + 片上 SRAM 驻留）

把 $Q$ 按行切成 $B_r \times d$ 的块 $Q_i$，把 $K, V$ 切成 $B_c \times d$ 的块 $K_j, V_j$，确保一个小块 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 完全塞得进片上 **SRAM（Shared Memory）**：

```text
HBM (慢, 大) ──读 Q_i 进 SRAM──▶ 固定 Q_i，外层常驻片上
               ──依次流式读 K_j, V_j──▶ 在 SRAM 内直接算 S_ij -> P_ij -> 累加到 (m_i, l_i, O_i)
                                        (S_ij, P_ij 用完即丢，绝不写回 HBM！)
             ◀──全部 K/V 扫完后，仅写回最终 O_i 一次到 HBM──
```

### 2.1 分块 Forward 极简伪代码（FA2 风格：外层遍历 $Q_i$，内层遍历 $K_j, V_j$）

```python
for Q_i in blocks(Q, B_r):           # 每个 Thread Block 独占一个 Q_i
    m_i = full([B_r], -inf)
    l_i = zeros([B_r])
    O_i = zeros([B_r, d])            # 维护未归一化分子，循环结束后统一除 l_i（FA2 省去内层反复除法）

    for K_j, V_j in blocks(K, V, B_c):
        S_ij = (Q_i @ K_j.T) / sqrt(d)         # [B_r, B_c] 全程留在 SRAM
        m_ij = rowmax(S_ij)
        P_ij = exp(S_ij - m_ij[:, None])       # [B_r, B_c] 用完即弃，不落 HBM
        l_ij = rowsum(P_ij)

        m_new = max(m_i, m_ij)
        alpha, beta = exp(m_i - m_new), exp(m_ij - m_new)
        l_i = alpha * l_i + beta * l_ij
        O_i = alpha[:, None] * O_i + beta[:, None] * (P_ij @ V_j)
        m_i = m_new

    write_to_HBM(O_i / l_i[:, None]) # 全程只写回最终输出 O_i 一次！
```

### 2.2 HBM IO 复杂度对比（设片上 SRAM 容量为 $M$）

| 实现 | 中间矩阵 $S, P$ 是否落 HBM | HBM 访存复杂度 | 显存峰值 |
| :--- | :--- | :--- | :--- |
| **标准 Attention** | ✅ 反复写读 $S$ 和 $P$ | $\Theta(Nd + N^2)$ | $O(N^2)$（长序列直接 OOM） |
| **FlashAttention** | ❌ 全程在 SRAM 消化 | $\Theta\big(\frac{N^2 d^2}{M}\big)$（当 $M \gg d^2$ 时远小于 $N^2$） | **$O(N)$**（只存 $O$ 与统计量） |

> **附注（训练反向传播的重计算思想）**：因为 Forward 不保存巨大的 $N \times N$ 矩阵 $P$，训练时只需保存极小的逐行 logsumexp $L_i = m_i + \log l_i$，Backward 时按块用 $Q_i, K_j, L_i$ 在 SRAM 里重算 $P_{ij} = e^{S_{ij} - L_i}$，并利用化简 $D_i = \text{rowsum}(dO_i \odot O_i)$ 避免存完整 $P$——同样是用廉价算力换昂贵 HBM 读写。

## 3. FA1 → FA2 → FA3 关键工程演进

- **FA1 → FA2**：改外层循环为 $Q_i$（消除对 $O_i$ 的反复 HBM 写回）、循环结束才统一除 $l_i$、优化 Warp 分工减少 Shared Memory 通信、增加序列维并行度。
- **FA3（Hopper H100 专用）**：利用 **TMA 异步硬件拷贝 + WGMMA 异步矩阵指令** 让计算与搬运深度流水重叠，并原生支持 **FP8** 低精度。

## 4. 合上笔记自测

- [ ] 为什么说 FlashAttention 是精确的（Exact）Attention，而不是稀疏/近似算法？
- [ ] 当序列长度 $N$ 从 4K 涨到 32K 时，标准 Attention 为什么会爆显存，而 FlashAttention 显存只线性增长？
- [ ] FA2 相比 FA1 把外层循环从遍历 $K_j, V_j$ 改成遍历 $Q_i$，省掉了什么 HBM 读写？
