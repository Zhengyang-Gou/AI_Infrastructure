---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 01-core-concepts
done: false
---

ni j# 06 · 端到端推理链路与核心指标

> **这一篇学完要搞懂：** 一条请求从进入 API Server 到流式吐完最后一个字经过哪些模块，以及各个环节分别对应哪几个核心性能指标。

## 1. 先看一个具体问题

用户反馈“模型回复太慢”，如果你只丢给他一个“我们集群吞吐达到了 5000 tokens/s”是完全答非所问的——慢到底是因为**排队太久（TTFT 爆炸）**、**吐字卡顿（P99 ITL 抖动）**，还是**单卡带宽见顶（TPOT 太高）**？必须把指标锚定到请求链路的每一环。

## 2. 它是怎么工作的？（请求链路 → 时间指标映射）

```text
用户请求 (t0)
  ├─▶ [API Server / CPU] 模板拼装 + Tokenizer
  ├─▶ [Scheduler / CPU]  排队等待 + 组 Batch + 分配 KV Block
  ├─▶ [GPU Prefill]      全量 Prompt 前向 + 首次采样 ──▶ 首 Token 返回 (t1)  [TTFT = t1 - t0]
  ├─▶ [GPU Decode 循环]  每轮生成 1 Token + 流式推回 (t2..tn)                 [ITL_i = t_i - t_{i-1}]
  └─▶ 遇 EOS / 上限结束 (tn) ─▶ 释放 KV 引用                                  [TPOT = (tn - t1)/(N - 1)]
```

## 3. 核心指标速查表

| 维度 | 指标 | 计算口径 | 对应定位的瓶颈 |
| :--- | :--- | :--- | :--- |
| **首字延迟** | **TTFT** | `t1 - t0` | 排队过长、Tokenization 阻塞、长 Prompt Prefill 算力不足 |
| **生成流畅度** | **TPOT / ITL** | 平均间隔 / 单次间隔 `t_i - t_{i-1}` | Decode 带宽受限、P99 ITL 暴露长 Prefill 阻塞或抢占抖动 |
| **有效容量** | **Goodput** | 同时满足 TTFT + TPOT SLO 的 req/s | **在线服务核心金标准**（高于裸吞吐的意义） |
| **算力效率** | **MFU** | `(有效模型 FLOPs / 耗时) / GPU 峰值 FLOPS` | 衡量计算密集度（Prefill 高、Decode 天然偏低） |
| **显存与缓存** | **KV 使用率 / APC 命中率** | 已占块比 / 命中前缀 Token 比 | 决定最大并发数与重复 Prefill 节省量 |

> **延伸阅读**：关于 Open-loop 泊松压测、ShareGPT/Mooncake Trace 与防止 Prefix Cache 测出假数据的实操细节，见 [04 · 性能剖析与压测 / 02-benchmark-methodology](../../04-profiling-and-benchmark/02-benchmark-methodology/README.md)。

## 4. 合上笔记自测

- [ ] 某配置让总输出吞吐提高了 20%，但大量请求的 TTFT 超过了 2s 的 SLO 线，它的 Goodput 是升了还是降了？
- [ ] 单条请求的生成速度是 `20 tokens/s`（`TPOT = 50ms`），当系统并发 64 条相同请求且 TPOT 维持在 50ms 时，整机 Output Throughput 是多少？
