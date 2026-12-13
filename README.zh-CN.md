# AI 基础设施学习

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

这是一个面向**大模型推理引擎**、**底层算子与图编译**及**分布式网算协同**方向的系统学习仓库，按自底向上的学习依赖链覆盖计算机底层底座、LLM 机理与硬件拓扑、算子与算法优化、主流推理引擎源码、分布式与 PD 分离，以及全栈性能剖析与回归压测。

深度笔记均以中文编写并按原子主题拆分子目录；英文主页与本页提供双语目录导航，完整项目架构与文件清单见 [ai_infra.md](ai_infra.md)，Obsidian 学习进度面板见 [PROGRESS.md](PROGRESS.md)。

## 项目目录

```text
AI_Infrastructure/
├── 01-Foundations/                  # 语言运行时、Infra 手撕、操作系统与工程环境
│   ├── 01-python-and-cpp/
│   ├── 02-infra-coding/
│   └── 03-os-and-env/
├── 02-LLM-and-Hardware/             # LLM 推理机理与架构、Roofline、GPU/拓扑与 CUDA/PyTorch 运行时
│   ├── 01-llm-basics/
│   └── 02-gpu-and-runtime/
├── 03-Kernels-and-Optimization/     # Attention 算子、Triton/CUTLASS/融合算子、图编译、量化与投机采样
│   ├── 01-attention-kernels/
│   ├── 02-triton-basics/
│   ├── 03-quantization/
│   ├── 04-speculative-decoding/
│   ├── 05-cutlass-and-fused-kernels/  (占位)
│   └── 06-graph-compilation/          (占位)
├── 04-Inference-Engines/            # 引擎核心机制、vLLM V1 源码精读、SGLang 架构对比
│   ├── core-mechanisms/
│   ├── vllm-v1/
│   └── sglang/                        (占位)
├── 05-Distributed-and-PD-Serving/   # 分布式并行、NCCL/DeepEP/NVSHMEM、RDMA、PD 分离与路由（占位）
│   ├── 01-parallelism/
│   ├── 02-collective-and-moe-comm/
│   ├── 03-rdma-and-ai-networking/
│   └── 04-pd-disaggregation-and-serving/
├── 06-Profiling-and-Benchmarking/   # nsys/ncu/PyTorch Profiler、Roofline 实测、EvalScope/GenAI-Perf
│   ├── 01-profiling-tools/
│   ├── 02-benchmark-methodology/
│   ├── 03-ncu-and-roofline-analysis/  (占位)
│   └── 04-automated-regression-bench/ (占位)
├── 07-Labs/                         # 可运行手撕代码、算子实验、压测脚本与异构芯片适配
├── repos/                           # 笔记对照源码快照（vllm）
├── ai_infra.md                      # 项目架构与完整目录/文件全景文档
├── PROGRESS.md                      # Obsidian 学习进度总览（关联 PROGRESS.base）
├── README.md
└── README.zh-CN.md
```

## 模块导航

| 模块 | 核心内容 | 入口 |
| --- | --- | --- |
| [01 · Foundations](01-Foundations/README.md) | Python `asyncio`/IPC、现代 C++ 与并发、`pybind11`（含 `nanobind`/Rust 占位）、Infra 高频手撕（LRU/LFU、Radix Tree、队列、限流、内存池）、Linux/NUMA/零拷贝/Docker（37 篇） | [01-Foundations/README.md](01-Foundations/README.md) |
| [02 · LLM & Hardware](02-LLM-and-Hardware/README.md) | Transformer/RoPE/MLA/MoE/混合与稀疏注意力、Roofline 与显存手算、GPU 整卡与微架构、CUDA Stream/Graph、PyTorch 运行时（含 Hopper/Blackwell 与单机拓扑占位）（22 篇） | [02-LLM-and-Hardware/README.md](02-LLM-and-Hardware/README.md) |
| [03 · Kernels & Optimization](03-Kernels-and-Optimization/README.md) | Online Softmax、FlashAttention/PagedAttention/FlashDecoding、Triton、量化基础与 W4A16/FP8、投机采样/MTP（含 CUTLASS/FlashInfer/融合算子与图编译占位）（11 篇） | [03-Kernels-and-Optimization/README.md](03-Kernels-and-Optimization/README.md) |
| [04 · Inference Engines](04-Inference-Engines/README.md) | [核心机制](04-Inference-Engines/core-mechanisms/README.md)（5 篇） → [vLLM V1 源码](04-Inference-Engines/vllm-v1/README.md)（37 篇）+ SGLang 占位 | [04-Inference-Engines/README.md](04-Inference-Engines/README.md) |
| [05 · Distributed & PD Serving](05-Distributed-and-PD-Serving/README.md) | TP/EP/PP/DP/CP/SP、NCCL/DeepEP/NVSHMEM、RDMA/RoCEv2、PD 分离全景与 `KVConnector`/DP 均衡/KV 事件流（4 篇 + 3 占位子目录） | [05-Distributed-and-PD-Serving/README.md](05-Distributed-and-PD-Serving/README.md) |
| [06 · Profiling & Benchmarking](06-Profiling-and-Benchmarking/README.md) | `nsys` 与 PyTorch Profiler、SLO 压测方法论与避坑（含 `ncu`/Roofline 联合剖析与 EvalScope/GenAI-Perf 回归占位）（4 篇） | [06-Profiling-and-Benchmarking/README.md](06-Profiling-and-Benchmarking/README.md) |
| [07 · Labs](07-Labs/README.md) | 可编译运行的手撕代码与单测、Triton/CUDA 算子实验、推理压测脚本与异构国产芯片适配（占位） | [07-Labs/README.md](07-Labs/README.md) |

## 源码快照（`repos/`）

- [`repos/vllm/`](repos/vllm/)：供 [`04-Inference-Engines/vllm-v1/`](04-Inference-Engines/vllm-v1/README.md) 笔记对照阅读的 vLLM V1 源码快照。

`repos/` 中的源码快照主要服务于对应笔记的行级定位；如需生产部署或升级版本，请以上游仓库文档为准。

## 使用方式

- 先浏览 [ai_infra.md](ai_infra.md) 了解完整目录架构与各专题定位，再按 `01` → `06` 顺序系统推进。
- 可将本仓库作为 Obsidian Vault 打开，通过 [PROGRESS.md](PROGRESS.md)（`PROGRESS.base`）统一勾选和统计各篇笔记的 `done` 完成状态。
- 实操代码与实验建议在 `07-Labs/` 下的独立环境运行，避免将模型权重、Checkpoint、日志和编译产物提交至版本控制。

## 致谢

本仓库学习和参考了 PyTorch、CUDA、Triton、CUTLASS、FlashAttention、FlashInfer、nano-vLLM、vLLM、SGLang、DeepEP、Mooncake、NIXL 等开源项目及相关论文，权威信息请以对应上游仓库和原始论文为准。
