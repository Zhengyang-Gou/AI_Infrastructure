---
module: 02-LLM-and-GPU-Systems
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

### 2.3 KV Cache 显存占用手算公式

**1. 通用公式（MHA / GQA / MQA）：**

$$\text{KV Cache 字节数} = 2 \times L \times B \times S \times n_{kv} \times d_{\text{head}} \times \text{bytes}$$

- **`2`**：代表 Key 和 Value 两份张量；
- **`L`**：Transformer 层数（每层各自维护一份 KV Cache）；
- **`B`**：并发请求数（Batch Size；若各请求长度不同，则把 $B \times S$ 替换为所有活跃请求的 Token 总数 $\sum S_i$）；
- **`S`**：单条请求当前已缓存的总长度（`Prompt 长度 + 已生成 Token 数`）；
- **`n_kv`**：KV Head 数（MHA 中等于 $n_q$，GQA 中远小于 $n_q$，MQA 中为 1）；
- **`d_head`**：单个 Head 维度（常见 128）；
- **`bytes`**：每个元素的字节数（FP16 / BF16 为 **2 B**，FP8 / INT8 为 **1 B**）。

**2. 现场代入算一遍（以常见 8B 模型 `L = 32, d_head = 128, FP16` 为例）：**

- **如果是 MHA（`n_kv = 32`）**：
  - 单 Token：$2 \times 32 \times 32 \times 128 \times 2\text{ B} = 524,288\text{ B} = \mathbf{512\text{ KiB}}$
  - 1 条 `2048` Token 请求：$2048 \times 512\text{ KiB} = \mathbf{1\text{ GiB}}$（并发 32 条就要吃掉 **32 GiB**！）
- **换成 GQA（`n_kv = 8`）**：
  - 单 Token：缩小到 1/4 → **$\mathbf{128\text{ KiB}}$**
  - 1 条 `2048` Token 请求：**$\mathbf{256\text{ MiB}}$**（并发 32 条只需 **8 GiB**）
- **再开启 FP8 KV Cache（`bytes = 1`）**：
  - 单 Token 再减半 → **$\mathbf{64\text{ KiB}}$**，1 条 `2048` Token 请求仅 **$\mathbf{128\text{ MiB}}$**，并发上限再翻倍！

**3. 补充：MLA 架构公式（DeepSeek 系列）：**

$$\text{KV}_{\text{MLA}}\text{ 单 Token 字节数} = L \times (d_c + d_R) \times \text{bytes}$$

（注意没有系数 `2`，因为 K、V 共享同一份压缩潜向量 $c_t^{KV}$；包含权重与整卡最大并发的完整手算见 [03 · Roofline 与手算公式](../03-roofline-and-math/01-Memory-and-KV-Cache-Math.md)。）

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
- [x] 脱离笔记手算：`L=80, n_kv=8, d_head=128`（Llama-3-70B）在 BF16 下，每 Token 占多少 KiB KV Cache？一条 4K 长度请求占多少 GiB？
