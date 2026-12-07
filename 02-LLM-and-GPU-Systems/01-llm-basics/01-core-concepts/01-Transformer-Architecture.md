---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 01-core-concepts
done: true
---

# 01 · Transformer 架构与推理张量流

> **这一篇学完要搞懂：** 一个 Decoder-only Transformer 里每个组件到底在做什么，以及把一条真实 Prompt 喂进模型后，从 **Prefill** 到 **Decode** 的**每一步张量维度**是怎么一步步变出下一个 Token 的。

## 1. 先看一个具体问题

当你给大模型输入一句 4 个 Token 的 Prompt（比如 `"什么是 KV Cache"`），模型最终吐出第 5 个 Token。中间经历了 32 层几乎一模一样的 Transformer Block——**数据到底在里面流经了哪些层？每一层输入和输出的张量长什么样？为什么第 2 轮生成（Decode）只输入 1 个 Token 就能接着往下说？**

## 2. 整体结构与单个 Transformer Block

现代大语言模型推理几乎都是 **Decoder-only Transformer**（如 Llama、Qwen、DeepSeek）。整体是一条自回归流水线：

```text
Token IDs ──▶ Token Embedding ──▶ L × Transformer Block ──▶ Final RMSNorm ──▶ LM Head ──▶ Logits ──▶ Sampling ──▶ Next Token
```

把其中一个 **Transformer Block**（以 Llama 类 Pre-Norm + SwiGLU 架构为例）放大看内部：

```text
x ──→ RMSNorm ──→ Self-Attention (RoPE + KV Cache) ──→ + ──→ RMSNorm ──→ MLP (SwiGLU) ──→ + ──→ output
│                                                      ↑  │                                ↑
└─────────────────────── 残差连接 1 ────────────────────┘  └────────── 残差连接 2 ───────────┘
```

每个组件各司其职，缺一不可：
1. **Token Embedding**：查表操作，把离散的整数 Token ID 映射成长度为 `H` 的连续向量。
2. **RMSNorm（归一化）**：把每个 Token 向量的数值尺度拉回稳定范围，防止深层网络数值爆炸或消失。现代 LLM 普遍采用 **Pre-Norm**（先做 Norm 再进 Attention / MLP）。
3. **Self-Attention**：让每个 Token 去“看”自己和前面所有历史 Token，把相关的上下文信息加权汇总过来；推理时会把算好的 K、V 存成 **KV Cache** 供后续复用。
4. **MLP（SwiGLU 前馈网络）**：对**每个 Token 独立**做一次升维非线性变换再降维回来（不跨 Token 交互）：
   $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$
   MLP 通常占整个模型**参数量与计算量的大头**（约 2/3 以上）。
5. **Residual Connection（残差连接）**：把子层输入直接加回输出，保留原始信息通路、缓解深层梯度消失。
6. **LM Head + Sampling**：把最后一层隐藏向量投影到词表大小 `Vocab`，得到每个候选词的打分（Logits），再按采样策略选出下一个 Token ID。

## 3. 手把手推演：一次 Prefill 的完整维度变化

设定一套直观的 Llama 类配置（GQA + SwiGLU）：

| 符号 | 含义 | 本例取值 |
| :--- | :--- | ---: |
| `B` | Batch Size（同时处理的请求数） | `1` |
| `S` | Prompt 的输入 Token 数 | `4` |
| `H` | 隐藏层维度（Hidden Size） | `4096` |
| `nq` / `nkv` | Query Head 数 / KV Head 数（每 4 个 Q 共享 1 组 KV） | `32` / `8` |
| `d` | 单个 Head 的维度（满足 `H = nq × d`） | `128` |
| `I` | MLP 中间升维宽度 | `14336` |
| `Vocab` | 词表大小 | `32000` |
| `L` | Transformer Block 层数 | `32` |

**任务：输入 4 个 Prompt Token，一次性并行算出第 5 个 Token，并建立初始 KV Cache。**

| 步骤 | 做什么操作 | 通用张量形状 | 本例具体形状 |
| :--- | :--- | :--- | :--- |
| 1. 输入 | Token ID 序列 | `[B, S]` | `[1, 4]` |
| 2. Embedding | 查权重表 `[Vocab, H]` | `[B, S, H]` | `[1, 4, 4096]` |
| 3. Attention 前 RMSNorm | 沿 `H` 维归一化，形状不变 | `[B, S, H]` | `[1, 4, 4096]` |
| 4. Q 投影 | `X · Wq`，权重 `[H, nq × d]` | `[B, S, nq × d]` | `[1, 4, 4096]` |
| 5. K、V 投影 | `X · Wk`、`X · Wv`，权重各 `[H, nkv × d]` | 各 `[B, S, nkv × d]` | 各 `[1, 4, 1024]` |
| 6. 拆分 Head 并转置（Q） | 把最后一维拆成 `nq × d` 再把 Head 提前 | `[B, nq, S, d]` | `[1, 32, 4, 128]` |
| 7. 拆分 Head 并转置（K、V） | 同理拆成 `nkv × d` 再转置 | 各 `[B, nkv, S, d]` | 各 `[1, 8, 4, 128]` |
| 8. RoPE & 写 KV Cache | 按位置 `0,1,2,3` 旋转 Q、K；**把旋后的 K 和 V 存进缓存** | 形状不变 | Q `[1,32,4,128]`，KV `[1,8,4,128]` |
| 9. Attention Scores | 每组 4 个 Q 与对应的 1 个 K 算 `QKᵀ / √d` | `[B, nq, S, S]` | `[1, 32, 4, 4]` |
| 10. Mask + Softmax | 上三角加 `-∞` 屏蔽未来 Token，沿末维做 Softmax | `[B, nq, S, S]` | `[1, 32, 4, 4]` |
| 11. 加权求和 | 用权重矩阵乘对应的 V | `[B, nq, S, d]` | `[1, 32, 4, 128]` |
| 12. 合并 Head | 转置回 `[B, S, nq, d]` 再拼平末两维 | `[B, S, H]` | `[1, 4, 4096]` |
| 13. 输出投影 + 残差 | 乘 `Wo: [H, H]`，再加回步骤 2 的输入 `x` | `[B, S, H]` | `[1, 4, 4096]` |
| 14. MLP 前 RMSNorm | 沿 `H` 维归一化 | `[B, S, H]` | `[1, 4, 4096]` |
| 15. Gate / Up 投影 | 分别乘 `Wgate: [H, I]`、`Wup: [H, I]` | 各 `[B, S, I]` | 各 `[1, 4, 14336]` |
| 16. SwiGLU 激活 | `SiLU(Gate) ⊙ Up`（逐元素相乘） | `[B, S, I]` | `[1, 4, 14336]` |
| 17. Down 投影 + 残差 | 乘 `Wdown: [I, H]`，再加回步骤 13 的输出 | `[B, S, H]` | `[1, 4, 4096]` |
| 18. 重复共 `L = 32` 层 | 每层形状完全一致，参数与 KV Cache 各自独立 | `[B, S, H]` | `[1, 4, 4096]` |
| 19. Final RMSNorm | 最后一层输出归一化 | `[B, S, H]` | `[1, 4, 4096]` |
| 20. **切取最后一个位置** | 只需要用最后位置预测第 5 个 Token，跳过前 3 个位置 | `[B, H]` | `[1, 4096]` |
| 21. LM Head | 乘 `[H, Vocab]` 得到词表上每个词的打分 Logits | `[B, Vocab]` | `[1, 32000]` |
| 22. Sampling | 从 32000 个分数里选出第 5 个 Token ID | `[B, 1]` | `[1, 1]` |

> **细节点说明**：
> - 步骤 9 的 `[1, 32, 4, 4]` 是数学逻辑形状；真实执行时 FlashAttention 不会把整张 `S×S` 矩阵写回显存。
> - 步骤 20 只对最后一个有效位置做 LM Head，可以省掉前面 `S - 1` 个位置的巨大词表投影计算（如果输入带 Padding，注意要取每条请求**最后一个非 Padding 有效位置**）。

## 4. 手把手推演：一次 Decode 的完整维度变化

Prefill 结束后，我们拿到了第 5 个 Token ID，并且每层都已经缓存好了前 4 个 Token 的 K、V（各为 `[1, 8, 4, 128]`）。

**任务：只把刚生成的第 5 个 Token 送进模型，预测第 6 个 Token。** 设当前已缓存长度为 `T = 4`，本次输入长度为 `1`，则 **Query 长度 = `1`，KV 总长度 = `T + 1 = 5`**：

| 步骤 | 做什么操作 | 通用形状 | 本例（`T = 4`） |
| :--- | :--- | :--- | :--- |
| 1. 新输入 → Embedding / Norm | 只处理最新 1 个 Token | `[B, 1] → [B, 1, H]` | `[1, 1] → [1, 1, 4096]` |
| 2. 算新 Q（拆 Head 后） | 只投影这 1 个 Token 的 Q | `[B, nq, 1, d]` | `[1, 32, 1, 128]` |
| 3. 算新 K、V（拆 Head 后） | 只投影这 1 个 Token 的 K、V | 各 `[B, nkv, 1, d]` | 各 `[1, 8, 1, 128]` |
| 4. **RoPE（用真实位置 `4`！）** | 旋转新 Q、K，并把新 K、V **追加到历史 KV Cache** | 缓存各变 `[B, nkv, T+1, d]` | 各变 `[1, 8, 5, 128]` |
| 5. Attention Scores | 仅 1 个新 Q 去点乘全部 `T+1` 个历史 K | `[B, nq, 1, T+1]` | `[1, 32, 1, 5]` |
| 6. Softmax & 乘全部 V | 对全部 `T+1` 个历史 V 加权求和 | `[B, nq, 1, d]` | `[1, 32, 1, 128]` |
| 7. 合并 Head / `Wo` / 残差 | 回到 Block 主干形状 | `[B, 1, H]` | `[1, 1, 4096]` |
| 8. MLP（Gate/Up → Down） | `[B, 1, H] → [B, 1, I] → [B, 1, H]` | `[B, 1, H]` | `[1, 1, 4096]` |
| 9. 过完 32 层 → LM Head → 采样 | 直接输出第 6 个 Token ID | `[B, Vocab] → [B, 1]` | `[1, 32000] → [1, 1]` |

> **记住三条维度变化口诀**：
> 1. **Block 外主干**永远是 `[B, 当前输入长度, H]`（Prefill 是 `S`，Decode 是 `1`）；
> 2. **MLP 内部**把 `H` 扩到 `I` 再缩回 `H`；
> 3. **Attention 最后两维**永远是 `[Query 长度, KV 长度]`（Prefill 是 `[S, S]`，Decode 是 `[1, T + 1]`）；且 Decode 的 RoPE 位置编号必须是真实历史位置 `T`（本例 `4`），不能重置为 `0`。

## 5. 常见模型架构变体对照

| 位置 | 常见变体 | 说明 |
| :--- | :--- | :--- |
| **归一化** | LayerNorm vs **RMSNorm**；Post-Norm vs **Pre-Norm** | RMSNorm 去掉减均值操作，计算更简洁 |
| **位置编码** | 绝对位置编码、ALiBi、**RoPE** | RoPE 通过旋转表达相对位置，是现代主流 |
| **Attention** | MHA、**GQA**、MQA、**MLA** | 越往右 KV Cache 越小、并发上限越高 |
| **FFN / MLP** | 传统 GELU FFN（2 个矩阵）、**SwiGLU**（3 个矩阵）、**MoE** | SwiGLU 是稠密主流；MoE 通过稀疏专家扩展总参 |
| **模型形态** | Encoder-only（理解）、Encoder-Decoder（翻译）、**Decoder-only**（生成） | 当前大语言模型几乎统一为 Decoder-only |

## 6. 合上笔记自测

- [x] 一个 Decoder-only Transformer Block 里有哪 4 个核心组成部分？两条残差连接分别绕过了什么？
- [x] 在 Prefill 的 22 步流程里，第 20 步为什么只取最后一个位置送进 LM Head，而不把全部 `S` 个位置都投影到词表？
- [x] 在 Decode 阶段输入新 Token 时，新生成的 K、V 和历史 KV Cache 是什么关系？RoPE 传入的位置编号应该怎么确定？
- [x] 为什么说“权重决定基础显存与带宽，Attention 产生并读取 KV Cache，MLP 占参数大头”？
