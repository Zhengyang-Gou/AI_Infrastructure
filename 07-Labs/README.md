# 07 · Labs（实操实验、压测脚本与异构后端）

本目录用于存放可编译、可运行的工程代码与真机实验，与 `01`–`06` 理论和源码笔记配套：

## 目录索引

| 子目录 | 对应模块与实验内容 | 状态 |
| :--- | :--- | :--- |
| [01 · Infra 手撕代码实验](01-infra-coding/README.md) | LRU/LFU、Radix Tree、线程安全队列、无锁 RingBuffer、限流器、内存池与单测（对应 [01 · Foundations](../01-Foundations/README.md)） | 待补充（占位） |
| [02 · 算子与 Runtime 实验](02-kernels-and-runtime/README.md) | Triton / CUDA 自定义融合算子、CUDA Stream / Graph 与量化脚本（对应 [02](../02-LLM-and-Hardware/README.md) / [03](../03-Kernels-and-Optimization/README.md)） | 待补充（占位） |
| [03 · 推理服务、通信与压测实验](03-serving-and-benchmarks/README.md) | vLLM / Nano-vLLM 压测、`nsys` / `ncu` 抓取、`nccl-tests` 与通信实验（对应 [04](../04-Inference-Engines/README.md) / [05](../05-Distributed-and-PD-Serving/README.md) / [06](../06-Profiling-and-Benchmarking/README.md)） | 待补充（占位） |
| [04 · 异构与国产芯片适配实验](04-heterogeneous-backends/README.md) | 选修分支：昇腾（Ascend / CANN）/ 寒武纪等国产芯片适配与评测记录 | 待补充（占位） |

> 建议在独立 Python / C++ 环境中运行实验，避免将模型权重、Checkpoint、日志和编译产物提交到版本控制。

---

[上一模块：06 · Profiling & Benchmarking](../06-Profiling-and-Benchmarking/README.md) · [项目架构文档](../ai_infra.md)
