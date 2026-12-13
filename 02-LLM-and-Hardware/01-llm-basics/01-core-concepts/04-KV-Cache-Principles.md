---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 01-core-concepts
done: true
---

# 04 · KV Cache 原理与生命周期

> **这一篇学完要搞懂：** KV Cache 为什么只存 K、V 不存 Q、它的完整分配回收生命周期，以及为什么连续显存预留必然导致严重碎片、逼出 Paged KV Cache。

## 1. 先看一个具体问题

没有 KV Cache 时，生成第 1000 个 Token 需要把前 999 个 Token 重新过一遍 32 层 Transformer 算出它们的 K、V，总计算量随生成长度 $N$ 暴涨到 $O(N^2)$。而历史 Token 的 K、V 在后续步骤中**永远不会改变**——把它们存下来，就是典型的 **用显存换计算**。

## 2. 它是怎么工作的？

### 2.1 为什么只缓存 K、V，不缓存 Q？

历史 Token 的 Query 只在当初计算它自己的输出时用过一次；后续新生成的第 $t$ 个 Token 只需要用自己的 **$Q_{\text{new}}$** 去和所有历史 $[K_{\text{cache}}; K_{\text{new}}]$ 做点积，再对 $[V_{\text{cache}}; V_{\text{new}}]$ 加权求和——历史 Q 永远不会再被用到。

### 2.2 生命周期与现代扩展

```text
请求到达 ─▶ Prefill 批量分配并写入 Prompt KV ─▶ Decode 每步读历史 KV 并追加 1 槽 ─▶ 请求结束释放引用
                                                    ├─ Prefix Cache: 共享前缀块暂不清空，留给后续复用
                                                    └─ Preemption: 显存不足时抢占释放（Recompute 或 Swap）
```

### 2.3 KV Cache 体积直觉与三种常见形态

- **MHA / GQA / MQA（随长度 $S$ 线性增长）**：每层都要同时存下 Key 和 Value 两份张量，单 Token 体积正比于 $2 \times L \times n_{kv} \times d_{\text{head}} \times \text{bytes}$（因此 GQA 把 $n_{kv}$ 缩成 $1/4$、FP8 把 $\text{bytes}$ 减半，都能成倍拉高并发上限）。
- **MLA（DeepSeek 系列）**：K、V 共享同一份低秩压缩潜向量 $c_t^{KV}$ 与解耦 RoPE 向量（无系数 `2`），单 Token 体积降为 $L \times (d_c + d_R) \times \text{bytes}$，大幅压缩长上下文显存占用。
- **Sliding Window Attention（SWA，如 Mistral / Gemma / 混合架构部分层）**：每个 Token 只关注最近 $W$ 个历史位置，因此该层 KV 长度**封顶于窗口大小 $W$**（循环复用槽位，不再随总长度 $S$ 无限增长）；当模型同时包含 Full Attention 与 SWA 层时，推理引擎（如 vLLM V1）会按 `KVCacheGroup` 分组管理各自的物理块回收生命周期。

> **完整手算与并发上限推导**：具体 8B / 70B / DeepSeek-V3 代入算例、单卡最大并发请求数及多卡 $\text{TP} > n_{kv}$ 陷阱，统一归口于 [03 · Roofline 与手算公式 / 01-Memory-and-KV-Cache-Math](../03-roofline-and-math/01-Memory-and-KV-Cache-Math.md)。

### 2.4 为什么不能给每条请求预留连续显存？

输出长度事先未知：
- **按 `max_model_len` 预留连续空间**：短请求浪费 70%+ 显存（严重内部碎片）。
- **按当前长度动态扩展**：每次扩容要搬迁整段历史 KV，进出交替留下大量无法利用的**外部碎片**。
- **解法（Paged KV Cache）**：把显存切成固定大小的物理 Block，用 `BlockTable` 做逻辑→物理映射，按需挂接新块、彻底消除外部碎片。

## 3. 连续预留 vs Paged KV Cache 对比

| 维度 | 连续空间预留 | Paged KV Cache（vLLM） |
| :--- | :--- | :--- |
| **显存利用率** | 极低（需按最大长度预留） | 高（仅最后一个块有极小尾碎片） |
| **前缀复用（Prefix Cache）** | 极难共享 | 天然支持（多请求 `BlockTable` 指向同一物理块 + 引用计数） |
| **Attention 寻址** | 简单线性指针偏移 | 需查 `BlockTable`（PagedAttention Kernel） |

## 4. 合上笔记自测

- [x] 缓存里存的 K 是施加 RoPE 之前的还是之后的？（提示：每个历史位置固定不变，存施加 RoPE 后的 K）
- [x] 有了 KV Cache 之后，单步 Decode 的显存读取量是常数 $O(1)$ 还是随上下文长度 $O(T)$ 增长？
- [x] 为什么不能为每条请求预先分配连续显存，Paged KV Cache 怎么同时解决碎片和前缀共享？
