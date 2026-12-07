# AI 基础设施学习

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

这是一个面向**大模型推理引擎**与**分布式网算协同**方向的系统学习仓库，覆盖计算机底层底座、GPU 与单机大模型系统、推理引擎核心源码，以及分布式与集群网络架构。

深度笔记均以中文编写并按原子主题拆分子目录；英文主页与本页提供双语目录导航，完整项目架构与文件清单见 [ai_infra.md](ai_infra.md)，Obsidian 学习进度面板见 [PROGRESS.md](PROGRESS.md)。

## 项目目录

```text
AI_Infrastructure/
├── 01-Foundations/                  # 语言运行时、Infra 手撕、操作系统与工程环境
│   ├── 01-python-and-cpp/
│   ├── 02-infra-coding/
│   └── 03-os-and-env/
├── 02-LLM-and-GPU-Systems/          # 推理机理、GPU/CUDA 运行时、算子量化、性能剖析
│   ├── 01-llm-basics/
│   ├── 02-gpu-and-runtime/
│   ├── 03-kernels-and-quant/
│   └── 04-profiling-and-benchmark/
├── 03-Inference-Engines/            # 引擎核心机制、vLLM V1 源码精读
│   ├── core-mechanisms/
│   └── vllm-v1/
├── 04-Distributed-and-Networking/   # 分布式并行、NCCL/DeepEP、RDMA、PD 分离（待整理）
├── 05-Labs/                         # 可运行手撕代码、算子实验与压测脚本
├── repos/                           # 笔记对照源码快照（nano-vllm、vllm）
├── ai_infra.md                      # 项目架构与完整目录/文件全景文档
├── PROGRESS.md                      # Obsidian 学习进度总览（关联 PROGRESS.base）
├── README.md
└── README.zh-CN.md
```

## 模块导航

| 模块 | 核心内容 | 入口 |
| --- | --- | --- |
| [01 · Foundations](01-Foundations/README.md) | Python `asyncio`/IPC、现代 C++ 与并发、`pybind11`、Infra 高频手撕（LRU/LFU、Radix Tree、队列、限流、内存池）、Linux/NUMA/零拷贝/Docker（37 篇） | [01-Foundations/README.md](01-Foundations/README.md) |
| [02 · LLM & GPU Systems](02-LLM-and-GPU-Systems/README.md) | Transformer/RoPE/MLA/MoE、Roofline 与显存手算、GPU 架构与 CUDA Stream/Graph、FlashAttention/PagedAttention/Triton、量化与投机采样、Profiling 与压测（33 篇） | [02-LLM-and-GPU-Systems/README.md](02-LLM-and-GPU-Systems/README.md) |
| [03 · Inference Engines](03-Inference-Engines/README.md) | [核心机制](03-Inference-Engines/core-mechanisms/README.md)（5 篇） → [vLLM V1 源码](03-Inference-Engines/vllm-v1/README.md)（36 篇） | [03-Inference-Engines/README.md](03-Inference-Engines/README.md) |
| [04 · Distributed & Networking](04-Distributed-and-Networking/README.md) | TP/DP/PP/EP 并行、NCCL 与 DeepEP、RDMA/RoCEv2、PD 分离、KV 传输与集群路由（待整理） | [04-Distributed-and-Networking/README.md](04-Distributed-and-Networking/README.md) |
| [05 · Labs](05-Labs/README.md) | 可编译运行的手撕代码与单测、轻量 Triton/CUDA 实验及推理压测脚本 | [05-Labs/README.md](05-Labs/README.md) |

## 源码快照（`repos/`）

- [`repos/nano-vllm/`](repos/nano-vllm/)：最小推理引擎源码快照，便于快速对照参考。
- [`repos/vllm/`](repos/vllm/)：供 [`03-Inference-Engines/vllm-v1/`](03-Inference-Engines/vllm-v1/README.md) 笔记对照阅读的 vLLM V1 源码快照。

`repos/` 中的源码快照主要服务于对应笔记的行级定位；如需生产部署或升级版本，请以上游仓库文档为准。

## 使用方式

- 先浏览 [ai_infra.md](ai_infra.md) 了解完整目录架构与各专题定位，再按 `01` → `04` 顺序系统推进。
- 可将本仓库作为 Obsidian Vault 打开，通过 [PROGRESS.md](PROGRESS.md)（`PROGRESS.base`）统一勾选和统计各篇笔记的 `done` 完成状态。
- 实操代码与实验建议在 `05-Labs/` 下的独立环境运行，避免将模型权重、Checkpoint、日志和编译产物提交至版本控制。

## 致谢

本仓库学习和参考了 PyTorch、CUDA、Triton、FlashAttention、nano-vLLM、vLLM、SGLang、DeepEP、Mooncake、NIXL 等开源项目及相关论文，权威信息请以对应上游仓库和原始论文为准。
