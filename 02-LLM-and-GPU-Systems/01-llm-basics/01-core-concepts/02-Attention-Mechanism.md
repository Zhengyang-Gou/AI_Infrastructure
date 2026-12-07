---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 01-core-concepts
done: true
---

# 02 · Attention 机制与 MHA / GQA / MQA

> **这一篇学完要搞懂：** Attention 到底是怎么用 Q、K、V 把上下文信息汇总到当前 Token 的，每一步公式为什么这样设计，多头注意力（MHA）怎么运转，以及 **MQA / GQA / MLA** 分别是怎么一步步把 KV Cache 省下来的。

## 1. 先看一个直观例子：Attention 到底在做什么？

读到一句话：“**小明把苹果递给了小红，她很高兴**”。模型看到“**她**”时，怎么知道“她”指的是前面的“小红”而不是“苹果”或“小明”？

Attention 的本质就是一次**按相关性打分、再加权汇总**的查表过程。输入 `X ∈ [B, S, H]` 会通过三组不同的线性权重投影出三个角色：

```text
Q = X · Wq   （Query：当前 Token “我想找什么样的信息？”）
K = X · Wk   （Key：  每个 Token “我身上贴着什么标签供别人匹配？”）
V = X · Wv   （Value：每个 Token “如果匹配中了我，我实际贡献的内容是什么？”）
```

![Attention 示意图](asset/image.png)

用“她”的 **Q** 去和前面每个字的 **K** 做相似度匹配——发现和“小红”的 K 匹配分最高，于是按归一化后的分数权重去对所有字的 **V** 求加权和，就把“小红”的语义信息聚合进了“她”的新表示里。

## 2. Scaled Dot-Product Attention 逐步拆解

标准缩放点积注意力的公式只有一行，但拆开有 **5 个关键步骤**：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}} + M_{\text{causal}}\right) V$$

1. **计算匹配分数（$QK^T$）**：第 $i$ 个 Token 的 $q_i$ 和第 $j$ 个 Token 的 $k_j$ 做向量内积，分数越高代表越相关。
2. **为什么要除以 $\sqrt{d}$？（缩放）**：
   - 当单头维度 $d$ 变大（如 $d=128$）时，两个向量做点积是 $d$ 项乘积相加，数值幅度会随 $\sqrt{d}$ 变大；
   - 分数过大时送进 Softmax，最大值对应的概率会无限逼近 `1`、其余全逼近 `0`（饱和），导致模型几乎只盯死 1 个位置且训练梯度消失；除以 $\sqrt{d}$ 可以把分数方差稳回正常范围。
3. **加上 Causal Mask（因果掩码）**：
   - Decoder-only 模型逐字生成时**不能偷看未来的 Token**，位置 `i` 只能关注 `0 ... i`：
   ```text
   Token 0:  ✓  ✗  ✗  ✗      (✓ = 允许关注，保留原分数)
   Token 1:  ✓  ✓  ✗  ✗      (✗ = 未来位置，分数加上 -∞)
   Token 2:  ✓  ✓  ✓  ✗
   Token 3:  ✓  ✓  ✓  ✓
   ```
   - 加上 $-\infty$ 后，经过下一部的 Softmax（$e^{-\infty} = 0$），未来位置的注意力权重严格归零。
4. **数值稳定 Softmax（归一化成概率权重）**：
   - 把一行分数变成非负且总和为 1 的概率分布；
   - 工程上必用**减最大值写法**，避免大数做 `exp` 直接溢出成 `inf`：
   $$\text{softmax}(s_i) = \frac{e^{s_i - \max(s)}}{\sum_j e^{s_j - \max(s)}}$$
5. **加权求和（$\text{weights} \times V$）**：按概率权重把所有可见历史 Token 的 $V$ 向量加权汇总，得到当前 Token 融合上下文后的新向量。

## 3. Multi-Head Attention（MHA）：为什么要拆成“多头”？

如果只用 1 套 Q/K/V，每个 Token 一次只能按一种模式去查上下文。把隐藏维度 `H` 拆成 `h` 个独立的子空间（每个 Head 维度 `d = H / h`），模型就可以**同时关注多种不同关系**（比如有的头盯紧邻词语法，有的头盯长距离指代，有的头盯标点段落结构），且各头完全并行计算。

**MHA 完整 4 步维度流**（输入 `X: [B, S, H]`，`h` 个头，`d = H / h`）：

```text
X                          [B, S, H]
  ↓ 1. 线性映射 (Wq, Wk, Wv)
Q / K / V                  [B, S, H]
  ↓ 2. 拆分成 h×d 并转置（把 Head 维提到 S 前面，便于各头独立并行算）
Q / K / V                  [B, h, S, d]
  ↓ 3. 每个头各自执行 Scaled Dot-Product Attention (QKᵀ / √d + Mask → Softmax)
scores / weights           [B, h, S, S]
  ↓ 4. 权重乘 V 得到每个头输出
head_out                   [B, h, S, d]
  ↓ 5. 转置回 [B, S, h, d] 拼接成 [B, S, H]，再乘输出投影 Wo: [H, H] 融合各头信息
Attention 输出             [B, S, H]
```

## 4. 从 MHA 到 MQA、GQA 与 MLA（核心：省 KV Cache！）

自回归生成时，每一步都要保存并反复读取所有历史 Token 的 K 和 V（即 **KV Cache**）。MHA 中每个 Query Head 都有自己独立的一组 K、V，上下文一长显存与读取带宽瞬间见顶。下面四种机制都在解决同一个问题：**尽量保住多头表达力，同时压低 KV Cache 大小**。

用同一个小模型举例：**`H = 512`，Query Head 数 `nq = 8`，单头维度 `d = 64`**，输入长度 `S`：

### 4.1 MHA（Multi-Head Attention）
- 8 个 Q Head，配 **8 个 K Head、8 个 V Head**（一对一，完全不共享）。
- 表达能力最强，但 KV Cache 体积最大（基准 100%）。

### 4.2 MQA（Multi-Query Attention）
- 保留 8 个独立的 Q Head，但**所有 8 个 Q Head 共同只用 1 个 K Head 和 1 个 V Head**。
- 因为 8 个 Q 依然各不相同，乘上同一套 K/V 还是能算出 8 组不同的注意力权重；KV Cache 瞬间缩小到 MHA 的 **1/8**，但过度共享可能轻微影响模型质量。

### 4.3 GQA（Grouped-Query Attention，现代主流折中）
- 把 8 个 Q Head **分成 2 组**（每组 4 个 Q Head），**每组共享 1 个 K Head 和 1 个 V Head**（共 2 组 KV）：
```text
Q Head 0, 1, 2, 3  ──共享──▶  KV Head 0
Q Head 4, 5, 6, 7  ──共享──▶  KV Head 1
```
- 两个边界特例：组数 `nkv = nq` 时退化为 **MHA**；组数 `nkv = 1` 时退化为 **MQA**。
- KV Cache 缩到 MHA 的 **1/4**，且精度几乎持平 MHA，因此成为 Llama-3 / Qwen 等稠密模型标配。

### 4.4 MLA（Multi-Head Latent Attention）
- MHA / GQA / MQA 改的是 **KV Head 的数量与共享方式**；而 DeepSeek 提出的 **MLA** 换了思路——直接把 KV 压缩成一个**极小的低秩潜向量**存入缓存，推理时靠矩阵结合律避免还原膨胀（详细推演见 [02 · MLA](../02-advanced-architectures/02-MLA.md)）。

### 4.5 统一维度与 KV 体积对比（`H=512, nq=8, d=64`，GQA 分 2 组）

| 机制 | Q 形状 | K 形状 | V 形状 | 每组 KV 被几个 Q 共享 | 相对 MHA 的 KV 体积 |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **MHA** | `[B, 8, S, 64]` | `[B, 8, S, 64]` | `[B, 8, S, 64]` | 1 | **100%** |
| **GQA** | `[B, 8, S, 64]` | `[B, 2, S, 64]` | `[B, 2, S, 64]` | 4 | **25%（1/4）** |
| **MQA** | `[B, 8, S, 64]` | `[B, 1, S, 64]` | `[B, 1, S, 64]` | 8 | **12.5%（1/8）** |
| **MLA** | 压缩再投影 | 缓存低秩潜向量 | 与 K 共享潜向量 | 全部 Q 共享 | 更低（详见 MLA 篇） |

> **注意**：GQA / MQA 在推理显存里**不会**真的把 K、V 复制成 8 份存放；缓存中只存 `nkv` 份，计算时让同组的多个 Q Head 直接读取同一份 K、V 即可。

## 5. Attention 在 Prefill 与 Decode 中的形状区别

- **Prefill（并行处理整段长度为 `S` 的 Prompt）**：
  - `Q: [B, nq, S, d]`、`K/V: [B, nkv, S, d]` → `Scores: [B, nq, S, S]`。
  - 计算量随序列长度呈 **$O(S^2)$** 平方增长；标准实现还会产生巨大的 `S × S` 中间矩阵，因此长 Prompt 下很吃算力与显存（FlashAttention 专门解决中间矩阵的反复显存读写）。
- **Decode（每步只输入 1 个新 Token，历史+当前共 `T` 个 KV）**：
  - `Q: [B, nq, 1, d]`、`K/V Cache: [B, nkv, T, d]` → `Scores: [B, nq, 1, T]`。
  - 单步计算量随上下文长度 `T` 呈 **$O(T)$** 线性增长，矩阵很“瘦”，主要开销在每一步反复从显存把长达 `T` 的历史 KV 读出来。

## 6. 容易搞混的 3 个误区

- **KV Cache 省的是“重复算历史 K/V”，不是“读历史 K/V”**：有了 KV Cache，Decode 每步依然要把全部 `T` 个历史 K、V 读出来和当前 Q 做点积，所以上下文越长 Decode 还是会越慢。
- **FlashAttention 不是近似算法**：它算出和标准公式完全一致的精确结果，只是通过分块把 `S × S` 中间矩阵留在片上缓存，减少显存搬运。
- **Causal Mask 只限制信息流向**：最朴素的写法依然会先把整个 `S × S` 算出来再把上三角置零，只有专门的融合 Kernel（如 FlashAttention）才会在循环里跳过上三角块。

## 7. 合上笔记自测

- [x] 用一句大白话解释 Q、K、V 各自扮演什么角色，以及为什么要把同一份输入 `X` 分别乘三个不同的权重矩阵 `Wq, Wk, Wv`？
- [x] Scaled Dot-Product Attention 里，除以 $\sqrt{d}$、加 Causal Mask、Softmax 减最大值，这三步各自是为了防止什么问题？
- [x] 当 `nq = 32, nkv = 8` 时，GQA 每个 KV Head 被几个 Query Head 共享？KV Cache 体积是同规模 MHA 的几分之几？
- [x] 请说明 Prefill 和 Decode 阶段 Attention Scores 的形状分别是 `[B, nq, ?, ?]`，为什么两者的复杂度一个是 $O(S^2)$、一个是 $O(T)$？
