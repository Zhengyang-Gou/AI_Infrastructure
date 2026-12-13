# 02 · 压测方法论与避坑

学会设计客观、可复现的推理性能压测，避开实习生做 benchmark 最容易踩的假数据陷阱。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [核心 SLO 指标与流量建模](01-Metrics-and-Traffic-Models.md) | TTFT/TPOT/ITL/P99/Goodput、固定并发 vs Poisson 到达、真实 Trace |
| 02 | [推理 Benchmark 常见失真与避坑](02-Benchmark-Pitfalls.md) | Prefix Cache 100% 命中假数据、Warmup、输出长度截断与公平对比 |

---

[上一专题：01 · Profiling 工具实战](../01-profiling-tools/README.md) · [返回 06 · Profiling & Benchmarking](../README.md) · [下一专题：03 · Nsight Compute (`ncu`) 与 Roofline 联合剖析](../03-ncu-and-roofline-analysis/README.md)
