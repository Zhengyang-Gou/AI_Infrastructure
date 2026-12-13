# 03 · Nsight Compute (`ncu`) 与 Roofline 联合剖析（待补充）

> 占位目录：补齐算子级微架构剖析，形成 `nsys`（系统时间线）+ `ncu`（Kernel 内部）联合定位闭环。

## 规划方向

- Nsight Compute（`ncu`）核心指标：SOL（Speed of Light）、Memory Throughput、Compute Throughput、Warp Stall Reasons
- Roofline 模型实测对齐：区分 Compute-Bound、HBM Bandwidth-Bound 与 Latency/Launch-Bound
- `nsys` 与 `ncu` 联合排查 CPU 调度气泡（Bubble）、NCCL 通信阻塞与单 Kernel 访存瓶颈

---

[上一节：02 · 压测方法论与避坑](../02-benchmark-methodology/README.md) · [返回 06 · Profiling & Benchmarking](../README.md) · [下一节：04 · 自动化回归压测基准](../04-automated-regression-bench/README.md)
