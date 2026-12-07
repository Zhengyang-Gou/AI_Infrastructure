# 03 · Inference Engines（推理引擎核心层）

本模块对应技术栈清单第三部分，按 **通用核心机制 → 工业级引擎源码（vLLM V1）** 的顺序展开，贯通请求接入、Continuous Batching 调度、Paged KV Cache、Prefix Cache、执行侧 Persistent Batch 与异步调度主循环。

## 目录索引

| 子模块 | 核心聚焦 | 掌握深度 |
| :--- | :--- | :--- |
| [core-mechanisms](core-mechanisms/README.md) | Scheduler、Continuous Batching、Paged KV Cache、Prefix Cache、Chunked Prefill（5 篇） | 【源码/实操】 |
| [vllm-v1](vllm-v1/README.md) | 工业级 vLLM V1 源码精读（`00–07`）：入口、EngineCore、调度、KV 块池、权重加载、模型执行与异步调度（36 篇） | 【源码/实操】 |

## 关联源码仓库

- Nano-vLLM 源码快照：[`repos/nano-vllm/`](../repos/nano-vllm/)
- vLLM 源码快照：[`repos/vllm/`](../repos/vllm/)

---

[上一模块：02 · LLM & GPU Systems](../02-LLM-and-GPU-Systems/README.md) · [下一模块：04 · Distributed & Networking](../04-Distributed-and-Networking/README.md) · [项目架构文档](../ai_infra.md)
