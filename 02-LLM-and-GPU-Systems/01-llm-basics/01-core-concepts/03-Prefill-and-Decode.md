---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 01-core-concepts
done: true
---

# 03 · Prefill 与 Decode 两阶段

> **这一篇学完要搞懂：** 为什么同一套模型权重在 Prefill 和 Decode 两个阶段表现出截然相反的硬件瓶颈，以及两者混跑时为什么会互相打架。

## 1. 先看一个具体问题

同一张 GPU 同时服务两类请求：请求 A 刚发来 8,000 字长文档（Prefill），请求 B 正在流畅地逐字输出（Decode）。如果不做隔离或切块，请求 A 一上来霸占 GPU 几百毫秒，请求 B 的用户屏幕直接卡死不动！

## 2. 它是怎么工作的？

```text
Prompt [B, S] ──▶ [Prefill 阶段] 并行算全量 Prompt，一次性建好 KV Cache ──▶ 采样出第 1 个 Token (决定 TTFT)
                                                                                  │
                  [Decode 阶段]  每步仅进 1 个新 Token [B, 1]，读历史 KV 并追加 ◀──┘
                                 循环直到 EOS / 长度上限 (决定 TPOT / ITL)
```

端到端生成延迟的粗略拆解：
$$\text{E2E Latency} \approx \text{TTFT} + (N_{\text{out}} - 1) \times \text{TPOT}$$

## 3. Prefill vs Decode 核心对比

| 维度 | Prefill（预填充） | Decode（逐词解码） |
| :--- | :--- | :--- |
| **单次输入形状** | `[B, S]`（整段 Prompt） | `[B, 1]`（每条请求仅 1 个新 Token） |
| **算子特征** | 大矩阵乘（GEMM），并行度高 | 瘦长矩阵向量乘（GEMV），并行度低 |
| **KV Cache 操作** | 批量写入初始 KV | 每步读全量历史 KV + 追加 1 个新 KV |
| **典型硬件瓶颈** | **Compute Bound（计算受限）** | **Memory Bandwidth Bound（显存带宽受限）** |
| **主导用户体验** | **TTFT**（首字等待） | **TPOT / ITL**（吐字流畅度） |
| **对症优化手段** | FlashAttention、Prefix Cache、FP8、Chunked Prefill | Continuous Batching、CUDA Graph、GQA/MLA、W4A16、投机采样 |

## 4. 两阶段混跑的冲突与系统解法

- **单机解法（Chunked Prefill）**：把 8,000 字长 Prompt 按 `Token Budget` 切成小块（如每次 512 tokens），和正在 Decode 的请求拼在同一个 Batch 里交错跑，大幅压平 P99 ITL。
- **集群解法（PD 分离）**：把 Prefill 节点（高算力配置）和 Decode 节点（高显存带宽/大 Batch 配置）物理拆分，通过 RDMA（NIXL / Mooncake）跨机传 KV，彻底消灭互相干扰。

## 5. 合上笔记自测

- [x] 首 Token 是在 Prefill 结束时采样出来的，还是额外跑一次 Decode 出来的？
- [x] 为什么把长 Prefill 和 Decode 放在同一张卡上直接串行混跑，会严重恶化在线请求的 P99 ITL？
