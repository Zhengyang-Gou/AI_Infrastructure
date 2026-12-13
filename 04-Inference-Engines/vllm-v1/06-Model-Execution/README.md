# 06 · Model Execution

**本章回答：执行计划怎样在执行侧增量维护，变成 GPU 输入张量、完成模型前向并交接采样结果？**

状态：已完成（Overview + 精简正文 2 篇）。

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | `SchedulerOutput`，以及已加载的模型、KV 张量和执行侧持久化批次状态 |
| 输出 | `ModelRunnerOutput`（或两阶段执行下的 `None` + `sample_tokens()` 产出的最终结果） |
| 本章负责 | `Executor → Worker → GPUModelRunner` 执行交接；Persistent Batch（`CachedRequestState` / `InputBatch`）增量维护；`CpuGpuBuffer` 锁页异步拷贝；`BlockTable` 与 GPU Triton `slot_mapping` 构造；`ForwardContext` 与模型前向；末位 Logits 切片、两阶段采样交接与 CPU–GPU 同步点 |
| 唯一终点 | 止于调用底层 Attention 接口与 `Sampler` 接口并返回 `ModelRunnerOutput`；底层 Attention 算子归第三章，采样原理归第二章，异步占位与多批在途归第 07 章 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 请求选择、token 预算、抢占与核心判停 | [03 · Scheduler](../03-Scheduler/README.md) |
| 物理块分配、引用计数、前缀缓存与回收 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 模型构造、权重加载、显存探测与 KV 张量初始化 | [05 · Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) |
| 多批在途 `batch_queue` 与 `AsyncScheduler` 异步占位 | [07 · Runtime Optimizations](../07-Runtime-Optimizations/README.md) |

## 2. 篇目目录

先读 [Overview](Overview.md) 建立从 `SchedulerOutput` 到 `ModelRunnerOutput` 的单步数据流，再按顺序精读 2 篇核心正文：

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 00 | [Model Execution Overview](Overview.md) | 两阶段执行流水线、核心组件分工与四组易混概念 |
| 01 | [Persistent Batch 与输入张量准备](Core-Modules/01-Persistent-Batch-and-Input-Preparation.md) | `_update_states()` 差量更新与 `condense()`、`CpuGpuBuffer` 异步 H2D、`BlockTable` 与 GPU Triton `slot_mapping` 手工推演 |
| 02 | [ForwardContext 与两阶段采样交接](Core-Modules/02-Forward-Context-and-Two-Phase-Sampling.md) | `set_forward_context()` 上下文注入、`hidden_states[logits_indices]` 末位切片、`execute_model`/`sample_tokens` 两阶段协议与 CPU–GPU 同步点 |

## 3. 源码入口

路径相对于 `repos/vllm/`；固定主线沿 `UniProcExecutor` + `GPUModelRunner`（`VLLM_USE_V2_MODEL_RUNNER=0`，`enforce_eager=True`，见 [总目录 §1](../README.md#1-固定运行配置)）。

| 文件 | 关注内容 |
| --- | --- |
| [uniproc_executor.py](../../../repos/vllm/vllm/v1/executor/uniproc_executor.py) | `UniProcExecutor.execute_model`、`sample_tokens` |
| [gpu_worker.py](../../../repos/vllm/vllm/v1/worker/gpu_worker.py) | `Worker.execute_model`、`sample_tokens` |
| [gpu_model_runner.py](../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `GPUModelRunner._update_states`、`_prepare_inputs`、`execute_model`、`sample_tokens`、`_bookkeeping_sync`、`ExecuteModelState` |
| [gpu_input_batch.py](../../../repos/vllm/vllm/v1/worker/gpu_input_batch.py) | `CachedRequestState`、`InputBatch`、`condense` |
| [block_table.py](../../../repos/vllm/vllm/v1/worker/block_table.py) | `BlockTable`、`compute_slot_mapping`、`_compute_slot_mapping_kernel` |
| [v1/utils.py](../../../repos/vllm/vllm/v1/utils.py) | `CpuGpuBuffer`（锁页 CPU/GPU 镜像缓冲与异步拷贝） |
| [forward_context.py](../../../repos/vllm/vllm/forward_context.py) | `ForwardContext`、`set_forward_context` |

[源码纵览](../00-Overview.md) · [上一章：Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) · [下一章：Runtime Optimizations](../07-Runtime-Optimizations/README.md)
