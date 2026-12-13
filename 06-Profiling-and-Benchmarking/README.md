# 06 · Profiling & Benchmarking（全栈性能剖析与回归压测）

本模块作为横切单机算子、推理引擎与分布式集群的性能工程闭环：用 `nsys` + `ncu` + PyTorch Profiler 联合定位 CPU 调度气泡、通信阻塞与单 Kernel 访存/计算瓶颈，并建立覆盖 TTFT / TPOT / ITL / Goodput 的自动化回归压测基准。

## 目录索引

| 子模块 | 核心聚焦 | 状态 |
| :--- | :--- | :--- |
| [01 · Profiling 工具实战](01-profiling-tools/README.md) | Nsight Systems（`nsys`）Timeline 读图、PyTorch Profiler / Chrome Trace 细粒度算子归因 | 2 篇 |
| [02 · 压测方法论与避坑](02-benchmark-methodology/README.md) | TTFT / TPOT / ITL / Goodput、Poisson 与真实 Trace、APC 命中失真避坑 | 2 篇 |
| [03 · Nsight Compute (`ncu`) 与 Roofline 联合剖析](03-ncu-and-roofline-analysis/README.md) | `ncu` 算子级访存/计算瓶颈定位、Roofline 实测对齐与 `nsys` + `ncu` 联合调优 | 待补充（占位） |
| [04 · 自动化回归压测基准](04-automated-regression-bench/README.md) | EvalScope / GenAI-Perf 自动化压测、SLO 边界扫描与版本性能回归基准 | 待补充（占位） |

---

[上一模块：05 · Distributed & PD Serving](../05-Distributed-and-PD-Serving/README.md) · [下一模块：07 · Labs](../07-Labs/README.md) · [项目架构文档](../ai_infra.md)
