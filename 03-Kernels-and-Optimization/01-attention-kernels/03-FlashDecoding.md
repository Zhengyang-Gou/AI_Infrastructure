---
module: 03-Kernels-and-Optimization
submodule: 01-attention-kernels
topic: 01-attention-kernels
done: false
---

# 03 · FlashDecoding（长上下文 Split-KV 并行）

> **这一篇学完要搞懂：** 为什么标准 FlashAttention 在「小 Batch + 长上下文 Decode」下会让 H100 上 80% 的 SM 闲置，以及 FlashDecoding 怎么沿 KV 序列维切分（Split-KV）并用 Online Softmax 归约把 HBM 带宽吃满。

## 1. 先算一笔真实账（SM 严重吃不饱的困境）

在 **H100（132 个 SM）** 上跑一个 GQA 模型（`n_q = 32, n_kv = 8`），场景是 **Batch = 2、上下文长度 64K** 的长文本 Decode：
- 标准 FlashAttention 按 `(batch, num_heads)`（或 GQA 下按 `(batch, num_kv_heads)`）启动 Thread Block：
  - 总共只启动了 $2 \times 8 = \mathbf{16}$ 个 Thread Block（就算按 `n_q` 切也才 $2 \times 32 = 64$ 个 Block）！
- **灾难结果**：132 个 SM 里有 **超过一半甚至 88% 的 SM 彻底闲着**！而那区区 16 个 SM 却要串行扫完 64K 长度的庞大 KV Cache，HBM 3.35 TB/s 的带宽连零头都跑不出来，长上下文 TPOT 直接爆炸！

## 2. 它是怎么工作的？（两阶段 Split-KV + Online Softmax 归约）

既然 `batch` 和 `heads` 维度不够切，**就往唯一巨大的维度——KV 序列长度 $T$ 上切一刀（Split-KV）**！把 64K 切成 $S = 16$ 段（每段 4K），总 Block 数立刻从 16 暴涨到 $16 \times 16 = \mathbf{256}$ 个，瞬间把 132 个 SM 全部塞满！

```text
阶段 1（并行扫描，256 个 Block 打满全部 SM）：
  64K KV 切 16 段 ─▶ SM_0 扫 [0..4K)   产出局部 (O_0, lse_0)
                     SM_1 扫 [4K..8K)  产出局部 (O_1, lse_1)
                     ...
                     SM_15 扫 [60K..64K) 产出局部 (O_15, lse_15)
                     (写回极小的临时缓冲: 仅 16 个向量 O_s 和 16 个标量 lse_s!)

阶段 2（轻量 Reduce Kernel，合并 16 段局部结果）：
  全局 lse = logsumexp(lse_0 .. lse_15)
  最终输出 O = Σ_s  exp(lse_s - lse) · O_s     <-- 数学上与单线程全量扫描 100% 精确等价！
```

### 2.1 数学等价性一行验证（为什么只需存 `lse` 标量）

回忆 [00 · Online Softmax](00-Online-Softmax.md)：定义每段 $s$ 的 log-sum-exp 为 $\text{lse}_s = m_s + \log l_s = \log \sum_{j \in s} e^{s_j}$。
每段局部输出为 $O_s = \frac{\sum_{j \in s} e^{s_j} v_j}{e^{\text{lse}_s}}$，则合并时每段真实权重占比恰好是 $\frac{e^{\text{lse}_s}}{\sum_k e^{\text{lse}_k}} = e^{\text{lse}_s - \text{lse}}$！所以 $O = \sum_s e^{\text{lse}_s - \text{lse}} O_s$ 精确无损。

## 3. 什么时候开启 Split-KV，什么时候不开？

| 负载场景 | `(batch × heads)` 并行度 | Split-KV 策略 | 原因 |
| :--- | :--- | :--- | :--- |
| **小 Batch + 长上下文（如 B=1~8, T=16K~128K）** | 远小于 SM 数 | **开启（如 `num_splits = 8~32`）** | 把全卡 SM 塞满吃尽 HBM 带宽，提速可达 **4x~8x** |
| **大 Batch + 短上下文（如 B=128, T=512）** | 已远超 SM 数 | **关闭（`num_splits = 1`）** | SM 本身已满载，强行切分反而多一次 Reduce Kernel 启动与临时读写开销 |

## 4. 合上笔记自测

- [ ] 为什么在长上下文小 Batch Decode 时，标准 FlashAttention 即使没有 CPU 气泡，实测 HBM 带宽利用率依然极低？
- [ ] FlashDecoding 阶段 1 需要把哪两个局部结果写回 HBM 供阶段 2 合并？阶段 2 的额外开销为什么在长上下文下可以忽略不计？
- [ ] 当 Batch 增大到 256、但每条请求只有 256 个历史 Token 时，是否还应该把 KV 切成很多 Split？为什么？
