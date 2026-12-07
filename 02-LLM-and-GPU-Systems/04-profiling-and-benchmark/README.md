# 04 · 性能剖析与压测（P0 必补闭环）

建立真机可复现的 Profiling 闭环：会用 `nsys` 与 PyTorch Profiler 读懂 Timeline 找瓶颈，会设计不失真的大模型推理压测。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · Profiling 工具实战](01-profiling-tools/README.md) | Nsight Systems（`nsys`）Timeline 读图、PyTorch Profiler 细粒度算子归因 | 2 篇 |
| [02 · 压测方法论与避坑](02-benchmark-methodology/README.md) | TTFT/TPOT/ITL/Goodput、Poisson 与真实 Trace、APC 命中失真避坑 | 2 篇 |

---

[上一节：03 · 算子、低精度与投机采样](../03-kernels-and-quant/README.md) · [返回 02 · LLM & GPU Systems](../README.md)
