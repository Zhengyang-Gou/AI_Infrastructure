# AI Infrastructure Learning

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

A structured learning repository focused on **LLM Inference Engines** and **Distributed Compute–Network Systems**—spanning systems foundations, GPU execution, inference engine internals, and multi-node serving.

In-depth notes are written in Chinese and organized into atomic topic files. This page and [README.zh-CN.md](README.zh-CN.md) provide bilingual navigation, while [ai_infra.md](ai_infra.md) holds the full project architecture & directory map and [PROGRESS.md](PROGRESS.md) tracks Obsidian reading progress.

## Directory Layout

```text
AI_Infrastructure/
├── 01-Foundations/                  # Python/C++ runtime, infra coding, OS & Linux/Docker
│   ├── 01-python-and-cpp/
│   ├── 02-infra-coding/
│   └── 03-os-and-env/
├── 02-LLM-and-GPU-Systems/          # LLM math, GPU/CUDA runtime, kernels/quant, profiling
│   ├── 01-llm-basics/
│   ├── 02-gpu-and-runtime/
│   ├── 03-kernels-and-quant/
│   └── 04-profiling-and-benchmark/
├── 03-Inference-Engines/            # Core scheduling/KV mechanisms, vLLM V1 source
│   ├── core-mechanisms/
│   └── vllm-v1/
├── 04-Distributed-and-Networking/   # Parallelism, NCCL/DeepEP, RDMA, PD disaggregation (planned)
├── 05-Labs/                         # Runnable implementations, benchmarks, and experiments
├── repos/                           # Vendored source snapshots for reading (nano-vllm, vllm)
├── ai_infra.md                      # Project architecture & complete directory/file map
├── PROGRESS.md                      # Obsidian study progress dashboard (with PROGRESS.base)
├── README.md
└── README.zh-CN.md
```

## Module Guide

| Module | Scope | Entry |
| --- | --- | --- |
| [01 · Foundations](01-Foundations/README.md) | Python `asyncio`/IPC, modern C++ & concurrency, `pybind11`, infra data structures (LRU/LFU, Radix Tree, queues, rate limiters, memory pools), Linux/NUMA/zero-copy/Docker (37 notes) | [01-Foundations/README.md](01-Foundations/README.md) |
| [02 · LLM & GPU Systems](02-LLM-and-GPU-Systems/README.md) | Transformer/RoPE/MLA/MoE, Roofline & memory math, GPU architecture, CUDA Stream/Graph, FlashAttention/PagedAttention/Triton, quantization, speculative decoding, profiling & benchmarking (33 notes) | [02-LLM-and-GPU-Systems/README.md](02-LLM-and-GPU-Systems/README.md) |
| [03 · Inference Engines](03-Inference-Engines/README.md) | [Core Mechanisms](03-Inference-Engines/core-mechanisms/README.md) (5 notes) → [vLLM V1 Source](03-Inference-Engines/vllm-v1/README.md) (36 notes) | [03-Inference-Engines/README.md](03-Inference-Engines/README.md) |
| [04 · Distributed & Networking](04-Distributed-and-Networking/README.md) | TP/DP/PP/EP, NCCL & DeepEP, RDMA/RoCEv2, PD disaggregation, KV transfer & cluster routing (planned) | [04-Distributed-and-Networking/README.md](04-Distributed-and-Networking/README.md) |
| [05 · Labs](05-Labs/README.md) | Compilable infra coding labs, lightweight Triton/CUDA experiments, and serving benchmarks | [05-Labs/README.md](05-Labs/README.md) |

## Source Snapshots (`repos/`)

- [`repos/nano-vllm/`](repos/nano-vllm/) — Minimal inference engine source snapshot for quick reference.
- [`repos/vllm/`](repos/vllm/) — vLLM V1 source snapshot referenced by [`03-Inference-Engines/vllm-v1/`](03-Inference-Engines/vllm-v1/README.md).

Treat vendored snapshots under `repos/` as reading references paired with the notes; consult upstream documentation before deploying or upgrading.

## How to Use This Repository

- Start from [ai_infra.md](ai_infra.md) for the complete architecture and file map, then follow modules `01` → `04` in order.
- Open the repository as an Obsidian vault and use [PROGRESS.md](PROGRESS.md) (`PROGRESS.base`) to track completion via each note's `done` frontmatter property.
- Run experiments in isolated Python/C++ environments under `05-Labs/` and keep model weights, checkpoints, logs, and build artifacts out of version control.

## Acknowledgements

This repository studies designs and implementations from open-source projects and papers including PyTorch, CUDA, Triton, FlashAttention, nano-vLLM, vLLM, SGLang, DeepEP, Mooncake, and NIXL. Their upstream repositories and original papers remain the authoritative sources.
