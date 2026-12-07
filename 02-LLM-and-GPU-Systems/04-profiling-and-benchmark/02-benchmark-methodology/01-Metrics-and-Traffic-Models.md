---
module: 02-LLM-and-GPU-Systems
submodule: 04-profiling-and-benchmark
topic: 02-benchmark-methodology
done: false
---

# 01 · 核心 SLO 指标与流量建模

> **这一篇学完要搞懂：** 为什么不能只看平均吞吐（Tokens/s）评价一个推理引擎，以及 **Goodput、P99 ITL、Poisson 到达分布** 在工业压测里到底怎么用。

## 1. 先看一个具体问题

你把 Chunked Prefill 关掉，发现总输出吞吐（Tokens/s）高了 5%，但线上用户疯狂投诉“打字机每隔 2 秒卡顿一下”——因为平均 TPOT 掩盖了被长 Prefill 阻塞时飙到 800ms 的 **P99 ITL（Inter-Token Latency）**！

## 2. 核心指标精确区分

| 指标 | 定义 | 衡量什么体验 / 系统能力 |
| :--- | :--- | :--- |
| **TTFT** | 请求发出 → 收到第 1 个 Token 的耗时 | 首字响应速度（受排队 + Prefill 耗时主导） |
| **TPOT** | `(总生成时间 - TTFT) / (输出 Token 数 - 1)` | 单条请求的**平均**逐字吐出间隔 |
| **ITL（P95 / P99）** | 相邻两个输出 Token 之间的**单次**间隔分布 | **真实卡顿感**（长 Prefill 抢占/GC 抖动会立刻暴露在 P99 ITL） |
| **Goodput（有效吞吐）** | **同时满足 TTFT 与 TPOT/ITL SLO 阈值**的最大请求速率（req/s 或 tokens/s） | **工业界唯一金标准**（脱离 SLO 谈裸吞吐没意义） |

## 3. 两种压测流量模型

1. **闭环固定并发（Closed-loop / Fixed Concurrency）**：始终维持 $C$ 个并发请求，结束一条立刻补一条。
   - *适合*：测引擎极限吞吐上限和显存边界。
   - *缺陷*：看不到真实排队雪崩（请求完成慢了发压端会自动减速）。
2. **开环泊松到达（Open-loop / Poisson Arrival, QPS = $\lambda$）**：按指数分布间隔独立发请求，不管系统卡没卡，新请求照来。
   - *适合*：测真实在线服务在多大 QPS 下开始排队雪崩、找 **Goodput 拐点**。
3. **真实数据集 Trace**：**ShareGPT**（通用对话）、**BurstGPT**（突发流量）、**Mooncake Trace**（长上下文 + 高前缀复用，极贴合 Agent 与 PD 分离研究）。

## 4. 合上笔记自测

- [ ] TPOT 和 P99 ITL 有什么区别？为什么开启 Chunked Prefill 往往能显著改善 P99 ITL？
- [ ] 什么是 **Goodput**？为什么在线服务的调度优化目标通常是最大化 Goodput 而不是最大化裸吞吐？
