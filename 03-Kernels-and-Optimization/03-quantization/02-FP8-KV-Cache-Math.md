---
module: 03-Kernels-and-Optimization
submodule: 03-quantization
topic: 03-quantization
done: false
---

# 02 · FP8 KV Cache 收益与权衡

> **这一篇学完要搞懂：** 为什么在大模型长上下文高并发服务里，单独把 KV Cache 量化成 FP8 往往比权重量化更能救命。

## 1. 先看一个具体问题

当并发数拉高或上下文长达 32K~128K 时，Decode 阶段 HBM 读取量里 **KV Cache 的体积甚至会超过模型权重本身**，而且 KV Cache 池直接被塞满导致大量请求排队或被抢占（Preemption）。

## 2. 它是怎么工作的？

写进 KV Cache 物理块之前把 BF16/FP16 的 K、V 乘以缩放因子转成 **FP8（常见 E4M3 格式）** 存下，Attention 读取时在片上乘回 scale 参与计算：

```text
写入 KV 池:  K, V (BF16, 2B) ── ÷ scale ──▶ 存入 Paged KV Pool (FP8 E4M3, 1B)
读取算 Attn: 从 HBM 读 FP8 KV (带宽减半!) ── × scale ──▶ FlashAttention / PagedAttention
```

**带来的三重直接系统收益（手算立刻见效）：**
1. **显存容量翻倍**：同样 35GB KV 显存池，**最大并发请求数直接翻倍（2x）**，大幅降低抢占率。
2. **长上下文 Attention 带宽减半**：Decode 读历史 KV 搬运字节数减半，直接压低长文本 TPOT。
3. **PD 分离网络传输量减半**：跨节点通过 RDMA（NIXL/Mooncake）搬运 KV Cache 时，网络传输时间和带宽消耗直接砍半！

## 3. Scale 粒度与精度权衡

| 缩放粒度 | 工程开销 | 精度表现 |
| :--- | :--- | :--- |
| **静态 Per-Tensor Scale** | 几乎零开销（提前校准） | 大多数模型足够稳，vLLM 默认支持 |
| **动态 Per-Token / Per-Head Scale** | 需额外存少量 FP32 scale | 抗离群值更强，长 CoT / 复杂推理更保精度 |

## 4. 合上笔记自测

- [ ] 开启 FP8 KV Cache 在 **单机显存**、**长上下文 Decode 带宽** 和 **PD 分离跨机传输** 三个维度分别带来什么收益？
- [ ] FP8 有 `E4M3` 和 `E5M2` 两种格式，为什么推理权重和 KV Cache 通常优先用 `E4M3`？（提示：尾数多 1 位、精度更高，推理不需要训练梯度那么大的指数动态范围）

[返回专题目录](README.md) · [上一篇：权重量化：W4A16 与 FP8](01-Weight-Quant-W4A16-and-FP8.md) · [下一专题：04 · 投机采样与 MTP](../04-speculative-decoding/README.md)
