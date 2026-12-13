# AI Infrastructure Learning

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

A structured learning repository focused on **LLM Inference Engines**, **GPU Kernels & Optimization**, and **Distributed Compute–Network Serving**—spanning systems foundations, LLM/hardware architecture, kernels & compilation, inference engine internals, multi-node PD disaggregation, and full-stack profiling & benchmarking.

In-depth notes are written in Chinese and organized into atomic topic files. This page and [README.zh-CN.md](README.zh-CN.md) provide bilingual navigation, while [ai_infra.md](ai_infra.md) holds the full project architecture & directory map and [PROGRESS.md](PROGRESS.md) tracks Obsidian reading progress.

## Directory Layout

```text
AI_Infrastructure/
├── 01-Foundations/                  # Python/C++ runtime, infra coding, OS & Linux/Docker
│   ├── 01-python-and-cpp/
│   ├── 02-infra-coding/
│   └── 03-os-and-env/
├── 02-LLM-and-Hardware/             # LLM math/architectures, GPU/Hopper/Blackwell, topology, CUDA/PyTorch
│   ├── 01-llm-basics/
│   └── 02-gpu-and-runtime/
├── 03-Kernels-and-Optimization/     # Attention kernels, Triton, CUTLASS, graph compilation, quant & spec decode
│   ├── 01-attention-kernels/
│   ├── 02-triton-basics/
│   ├── 03-quantization/
│   ├── 04-speculative-decoding/
│   ├── 05-cutlass-and-fused-kernels/  (placeholder)
│   └── 06-graph-compilation/          (placeholder)
├── 04-Inference-Engines/            # Core scheduling/KV mechanisms, vLLM V1 source, SGLang
│   ├── core-mechanisms/
│   ├── vllm-v1/
│   └── sglang/                        (placeholder)
├── 05-Distributed-and-PD-Serving/   # Parallelism, NCCL/DeepEP/NVSHMEM, RDMA, PD disaggregation (placeholders)
│   ├── 01-parallelism/
│   ├── 02-collective-and-moe-comm/
│   ├── 03-rdma-and-ai-networking/
│   └── 04-pd-disaggregation-and-serving/
├── 06-Profiling-and-Benchmarking/   # nsys, ncu, PyTorch Profiler, Roofline, EvalScope/GenAI-Perf
│   ├── 01-profiling-tools/
│   ├── 02-benchmark-methodology/
│   ├── 03-ncu-and-roofline-analysis/  (placeholder)
│   └── 04-automated-regression-bench/ (placeholder)
├── 07-Labs/                         # Runnable labs, kernel experiments, benchmarks & heterogeneous backends
├── repos/                           # Vendored source snapshot for reading (vllm)
├── ai_infra.md                      # Project architecture & complete directory/file map
├── PROGRESS.md                      # Obsidian study progress dashboard (with PROGRESS.base)
├── README.md
└── README.zh-CN.md
```

## Module Guide

| Module | Scope | Entry |
| --- | --- | --- |
| [01 · Foundations](01-Foundations/README.md) | Python `asyncio`/IPC, modern C++ & concurrency, `pybind11` (+ `nanobind`/Rust placeholder), infra data structures (LRU/LFU, Radix Tree, queues, rate limiters, memory pools), Linux/NUMA/zero-copy/Docker (37 notes) | [01-Foundations/README.md](01-Foundations/README.md) |
| [02 · LLM & Hardware](02-LLM-and-Hardware/README.md) | Transformer/RoPE/MLA/MoE/Hybrid & Sparse Attention, Roofline & memory math, GPU composition & execution model, CUDA Stream/Graph, PyTorch runtime (+ Hopper/Blackwell & NVLink/PCIe topology placeholder) (22 notes) | [02-LLM-and-Hardware/README.md](02-LLM-and-Hardware/README.md) |
| [03 · Kernels & Optimization](03-Kernels-and-Optimization/README.md) | Online Softmax, FlashAttention/PagedAttention/FlashDecoding, Triton, quantization fundamentals & W4A16/FP8, speculative decoding/MTP (+ CUTLASS/FlashInfer/fused kernels & graph compilation placeholders) (11 notes) | [03-Kernels-and-Optimization/README.md](03-Kernels-and-Optimization/README.md) |
| [04 · Inference Engines](04-Inference-Engines/README.md) | [Core Mechanisms](04-Inference-Engines/core-mechanisms/README.md) (5 notes) → [vLLM V1 Source](04-Inference-Engines/vllm-v1/README.md) (37 notes) + SGLang placeholder | [04-Inference-Engines/README.md](04-Inference-Engines/README.md) |
| [05 · Distributed & PD Serving](05-Distributed-and-PD-Serving/README.md) | TP/EP/PP/DP/CP/SP, NCCL/DeepEP/NVSHMEM, RDMA/RoCEv2, PD disaggregation overview & `KVConnector`/DP Balancing/KV Events (4 notes + 3 placeholder tracks) | [05-Distributed-and-PD-Serving/README.md](05-Distributed-and-PD-Serving/README.md) |
| [06 · Profiling & Benchmarking](06-Profiling-and-Benchmarking/README.md) | `nsys` & PyTorch Profiler, SLO metrics & benchmark pitfalls (+ `ncu`/Roofline & EvalScope/GenAI-Perf regression placeholders) (4 notes) | [06-Profiling-and-Benchmarking/README.md](06-Profiling-and-Benchmarking/README.md) |
| [07 · Labs](07-Labs/README.md) | Compilable infra coding labs, Triton/CUDA experiments, serving benchmarks & optional heterogeneous backend notes (placeholders) | [07-Labs/README.md](07-Labs/README.md) |

## Source Snapshots (`repos/`)

- [`repos/vllm/`](repos/vllm/) — vLLM V1 source snapshot referenced by [`04-Inference-Engines/vllm-v1/`](04-Inference-Engines/vllm-v1/README.md).

Treat vendored snapshots under `repos/` as reading references paired with the notes; consult upstream documentation before deploying or upgrading.

## How to Use This Repository

- Start from [ai_infra.md](ai_infra.md) for the complete architecture and file map, then follow modules `01` → `06` in order.
- Open the repository as an Obsidian vault and use [PROGRESS.md](PROGRESS.md) (`PROGRESS.base`) to track completion via each note's `done` frontmatter property.
- Run experiments in isolated Python/C++ environments under `07-Labs/` and keep model weights, checkpoints, logs, and build artifacts out of version control.

## Acknowledgements

This repository studies designs and implementations from open-source projects and papers including PyTorch, CUDA, Triton, CUTLASS, FlashAttention, FlashInfer, nano-vLLM, vLLM, SGLang, DeepEP, Mooncake, and NIXL. Their upstream repositories and original papers remain the authoritative sources.
