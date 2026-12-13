---
module: 06-Profiling-and-Benchmarking
submodule: 02-benchmark-methodology
topic: 02-benchmark-methodology
done: false
---

# 01 · 核心 SLO 指标与流量建模

> **这一篇学完要搞懂：** 为什么不能只看平均吞吐（Tokens/s）评价一个推理引擎、开环泊松到达下的 **Hockey-stick（曲棍球棒）排队延迟雪崩规律**，以及 **Goodput** 如何定义在线服务的真实容量上限。

## 1. 先看一个具体问题

你把 Chunked Prefill 关掉，发现总输出吞吐（Tokens/s）高了 5%，但线上用户疯狂投诉“打字机每隔 2 秒卡顿一下”——因为平均 TPOT 掩盖了被长 Prefill 阻塞时飙到 800ms 的 **P99 ITL（Inter-Token Latency）**！另一边，压测同学用固定并发跑出 3000 tokens/s，一上线按同等 QPS 放量，TTFT 却直接炸到 15 秒——因为压测模型选错了。

## 2. 在线压测核心指标口径（面向 SLO 治理）

> 基础请求链路映射（TTFT / TPOT / MFU / MBU）见 [06 · 端到端推理链路与核心指标](../../02-LLM-and-Hardware/01-llm-basics/01-core-concepts/06-LLM-Inference-Metrics.md)；压测阶段重点盯紧以下 4 个决定容量验收的口径：

| 指标 | 定义 | 压测视角下抓什么问题 |
| :--- | :--- | :--- |
| **P95 / P99 TTFT** | 95%/99% 请求的首字等待上限 | 暴露**排队雪崩**、长 Prompt Prefill 阻塞或 PD 分离 KV 传输慢 |
| **TPOT** | `(总生成时间 - TTFT) / (输出 Token 数 - 1)` | 单请求的平均吐字速度（受 Decode 带宽与并发 Batch 大小主导） |
| **P95 / P99 ITL** | 相邻两个输出 Token 之间的**单次**间隔分布 | **真实卡顿感**（长 Prefill 抢占、Python GC 或通信抖动立刻暴露在 P99 ITL） |
| **Goodput（有效吞吐）** | **同时满足 TTFT 与 TPOT/ITL SLO 阈值**的最大请求速率（req/s 或 tokens/s） | **在线服务唯一金标准**（脱离 SLO 谈裸吞吐毫无工程意义） |

## 3. 两种压测流量模型与排队雪崩直觉

1. **闭环固定并发（Closed-loop / Fixed Concurrency）**：客户端始终维持 $C$ 个在途请求，完成 1 条立刻补发 1 条。
   - *适合*：摸底单机最大显存并发、算子极限吞吐（Batch 扫参曲线）。
   - *致命盲区*：自带“负反馈限速”——系统一慢，客户端发压速率自动跟着慢，**完全掩盖真实线上的排队雪崩**！
2. **开环泊松到达（Open-loop / Poisson Arrival, QPS = $\lambda$）**：按指数分布间隔独立发请求，不管服务端卡没卡，新请求照样源源不断涌入。
   - **排队论直觉（Hockey-stick 曲棍球棒曲线）**：设系统极限服务速率为 $\mu$、负载率 $\rho = \lambda / \mu$，排队等待时间近似正比于 $\frac{\rho}{1 - \rho}$——

```text
P99 TTFT / ITL
  ▲                                        /
  │                                       /  ◀ ρ → 1：队列无限积压，延迟指数雪崩！
  │                                     ╱
  │ - - - - - - - - - - - - - - - - - ╱- - - -  SLO 红线 (如 TTFT ≤ 2s)
  │                                 ╱ ▲
  │                               ╱   │
  │──────────────────────────────╯    └── 拐点对应的 QPS = 最大 Goodput！
  └──────────────────────────────────────────▶ 请求到达率 QPS (λ)
```

   - **核心工程结论**：在拐点之前，增加 QPS 几乎不涨延迟、吞吐线性提升；一旦跨过拐点，哪怕只多加 5% 流量，排队长度和 TTFT 就会呈指数级爆炸！压测的真正目标就是**精准画出这条曲线，找到贴近 SLO 红线的最大 Goodput 拐点**。
3. **工业标准负载 Trace**：
   - **ShareGPT**：中短上下文通用多轮对话；
   - **BurstGPT**：带明显潮汐波峰与突发流量的生产分布；
   - **Mooncake Trace**：超长上下文 + 高前缀复用（System Prompt / 多轮 RAG / Agent），最贴合 Prefix Cache 与 PD 分离研究。

## 4. 合上笔记自测

- [ ] TPOT 和 P99 ITL 有什么区别？为什么开启 Chunked Prefill 往往能显著改善 P99 ITL？
- [ ] 为什么用「闭环固定并发」测出的极限吞吐，换算成 QPS 放进「开环泊松压测」往往会直接触发 TTFT 雪崩？
- [ ] 什么是 **Goodput**？在上面的 Hockey-stick 曲线中，Goodput 拐点位于哪里？

> [!note]- 参考答案
>
> 1. **TPOT 是整条请求的平均步间耗时，P99 ITL 是单步最差 1% 的卡顿尖峰**：关闭 Chunked Prefill 时，一旦有长 Prompt 插队独占 GPU 几百毫秒，正在 Decode 的请求就会瞬间卡住一次（P99 ITL 飙升），哪怕平摊到 200 个输出 token 里平均 TPOT 只涨了一点点；Chunked Prefill 把长 Prefill 切碎与 Decode 交错执行，直接削平 P99 ITL 尖峰。
>
> 2. **闭环压测掩盖了到达抖动与队列积压**：真实泊松流量存在瞬时并发突刺（$\lambda$ 局部超过 $\mu$）；闭环压测在系统变慢时会自动拖慢发请求频率，而开环流量持续涌入，当平均负载率 $\rho \to 1$ 时排队延迟按 $\frac{\rho}{1-\rho}$ 指数级爆炸，导致 TTFT 远超 SLO。
>
> 3. **同时满足 TTFT 与 TPOT/ITL SLO 约束的最大有效请求/token 速率**：在 Hockey-stick 曲线中，它位于延迟曲线刚触及 SLO 红线的最大 QPS 拐点处；超过该点后虽然 GPU 还在满负荷产裸吞吐，但大量请求已超时违约，有效 Goodput 反而暴跌。

[返回专题目录](README.md) · [下一篇：推理 Benchmark 常见失真与避坑](02-Benchmark-Pitfalls.md)
