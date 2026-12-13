# 04 · Inference Engines（主流推理引擎架构与源码）

本模块按 **通用核心机制 → 工业级主引擎源码精读（vLLM V1）→ 主流引擎横向对照** 的顺序展开，贯通请求接入、Continuous Batching 调度、Paged KV Cache、Prefix Cache、Chunked Prefill、Persistent Batch 与异步调度主循环。

## 目录索引

| 子模块 | 核心聚焦 | 状态 |
| :--- | :--- | :--- |
| [core-mechanisms](core-mechanisms/README.md) | Scheduler、Continuous Batching、Paged KV Cache、Prefix Cache、Chunked Prefill | 5 篇 |
| [vllm-v1](vllm-v1/README.md) | 工业级 vLLM V1 源码精读（`00–07`）：入口、EngineCore、调度、KV 块池、权重加载、模型执行与异步/投机调度 | 37 篇 |
| [sglang](sglang/README.md) | SGLang 架构对比：RadixAttention、Zero-Overhead Scheduler、MoE/PD 实践 | 待补充（占位） |

## 关联源码仓库

- vLLM 源码快照：[`repos/vllm/`](../repos/vllm/)

---

[上一模块：03 · Kernels & Optimization](../03-Kernels-and-Optimization/README.md) · [下一模块：05 · Distributed & PD Serving](../05-Distributed-and-PD-Serving/README.md) · [项目架构文档](../ai_infra.md)
