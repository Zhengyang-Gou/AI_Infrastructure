# 02 · LLM & GPU Systems（GPU 与大模型单机层）

本模块对应技术栈清单第二部分，回答单卡跑大模型的四个核心问题：**显存吃在哪、计算慢在哪、怎么在不卷手写汇编的前提下提速、以及怎么用工具抓出真实瓶颈**。

## 目录索引

| 子模块 | 细分专题 | 掌握深度 |
| :--- | :--- | :--- |
| [01 · 大模型推理机理](01-llm-basics/README.md) | `01-core-concepts`、`02-advanced-architectures`、`03-roofline-and-math`（11 篇） | 【手写/熟练】 |
| [02 · GPU 硬件与运行时](02-gpu-and-runtime/README.md) | `01-gpu-architecture`、`02-cuda-execution`、`03-pytorch-runtime`（8 篇） | 【原理/实操】 |
| [03 · 算子、低精度与投机采样](03-kernels-and-quant/README.md) | `01-attention-kernels`、`02-triton-basics`、`03-quantization`、`04-speculative-decoding`（10 篇） | 【原理/轻实操】 |
| [04 · 性能剖析与压测](04-profiling-and-benchmark/README.md) | `01-profiling-tools`、`02-benchmark-methodology`（4 篇） | 【源码/实操】 |

---

[上一模块：01 · Foundations](../01-Foundations/README.md) · [下一模块：03 · Inference Engines](../03-Inference-Engines/README.md) · [项目架构文档](../ai_infra.md)
