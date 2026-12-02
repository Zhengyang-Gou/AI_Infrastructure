# 06 · Model Execution

**本章回答：执行计划怎样在执行侧增量维护，变成 GPU 输入张量、完成模型前向并交接采样结果？**

状态：边界与阅读蓝图已完备；正文待写。

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | `SchedulerOutput`，以及已加载的模型、KV 张量和执行侧持久化批次状态 |
| 输出 | `ModelRunnerOutput`（或两阶段执行下的 `None` + `sample_tokens()` 产出的最终结果） |
| 本章负责 | `Executor → Worker → GPUModelRunner` 执行交接；Persistent Batch（`CachedRequestState` / `InputBatch`）增量维护；`input_ids` / `positions` / `BlockTable` / `slot_mapping` 构造与 H2D 搬运；`ForwardContext` 与模型前向；`LinearBase → QuantMethod` 算子派发抽象；两阶段采样交接与 `ModelRunnerOutput` |
| 唯一终点 | 止于调用 Attention 接口（交给 07）与 `Sampler` 接口（交给 08）；不展开具体后端的 Attention kernel 实现与采样算法 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 请求选择、token 预算、抢占与核心判停 | [03 · Scheduler](../03-Scheduler/README.md) |
| 物理块分配、引用计数、前缀缓存与回收 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 模型构造、权重加载、显存探测与 KV 张量初始化 | [05 · Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) |
| Attention 后端选择、物理 KV 布局、后端 Metadata 与 kernel 调用 | [07 · Attention Backend](../07-Attention-Backend/README.md) |
| logits 变换、惩罚约束、随机采样与 logprobs 算法 | [08 · Sampling](../08-Sampling/README.md) |
| `torch.compile`、CUDA Graph 捕获/重放、异步调度与推测路径 | [09 · Runtime Optimizations](../09-Runtime-Optimizations/README.md) |

## 2. 篇目规划与行文结构

先读本章 `Overview`（待写）建立从 `SchedulerOutput` 到 `ModelRunnerOutput` 的单步数据流，再按 01 → 04 顺序深入。每篇 Core-Modules 统一按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，单篇控制在 100～150 行。

| 顺序 | 计划篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | Executor 交接与 Persistent Batch 增量维护 | `UniProcExecutor` → `Worker` → `GPUModelRunner._update_states()`；`CachedRequestState` 与 `InputBatch` 如何用差量更新替代全量重建 |
| 02 | 输入张量、BlockTable 与 slot_mapping 构造 | `_prepare_inputs()`、`BlockTable` 与 `slot_mapping` 映射计算、预分配 CPU pinned 缓冲与异步 H2D 拷贝 |
| 03 | ForwardContext、模型前向与算子派发抽象 | `set_forward_context()` 传递批次上下文、模型前向调用链、`LinearBase → LinearMethodBase (QuantMethod)` 动态派发机制（衔接量化与自定义 Kernel） |
| 04 | Logits 切片、两阶段采样交接与输出回传 | `ExecuteModelState` 暂存隐藏状态、`compute_logits()` 只切最后 token、`execute_model`/`sample_tokens` 两阶段协议与 CPU–GPU 同步点 |

## 3. 源码入口

路径相对于 `04-vLLM-Source/vllm/`；固定主线沿 `UniProcExecutor` + `GPUModelRunner`（`VLLM_USE_V2_MODEL_RUNNER=0`，`enforce_eager=True`，见 [总目录 §1](../README.md#1-固定运行配置)）。

| 文件 | 关注内容 |
| --- | --- |
| [uniproc_executor.py](../../vllm/vllm/v1/executor/uniproc_executor.py) | `UniProcExecutor.execute_model`、`sample_tokens`、`AsyncOutputFuture` |
| [gpu_worker.py](../../vllm/vllm/v1/worker/gpu_worker.py) | `Worker.execute_model`、`sample_tokens` |
| [gpu_model_runner.py](../../vllm/vllm/v1/worker/gpu_model_runner.py) | `GPUModelRunner._update_states`、`_prepare_inputs`、`execute_model`、`sample_tokens`、`ExecuteModelState` |
| [gpu_input_batch.py](../../vllm/vllm/v1/worker/gpu_input_batch.py) | `CachedRequestState`、`InputBatch`（执行侧持久化批次缓冲） |
| [block_table.py](../../vllm/vllm/v1/worker/block_table.py) | `BlockTable`、`MultiGroupBlockTable`、`SlotMappingMode` |
| [forward_context.py](../../vllm/vllm/forward_context.py) | `ForwardContext`、`BatchDescriptor`、`set_forward_context` |
| [linear.py](../../vllm/vllm/model_executor/layers/linear.py) | `LinearBase`、`LinearMethodBase`、`UnquantizedLinearMethod`（算子与量化派发抽象） |

## 4. 验收

读完本章应能回答：

- 为什么 vLLM V1 要在 Worker 侧维护 Persistent Batch（`InputBatch`）而不是每步按调度计划从头拼装所有输入张量？
- 给定请求的逻辑位置、块大小和物理 `block_table`，如何手算出每个 token 对应的 `slot_mapping`？
- `GPUModelRunner` 怎样通过预分配 CPU pinned 缓冲与异步拷贝压低每轮的 CPU 准备与 H2D 开销？
- 模型 `forward()` 为什么不把 `attn_metadata` 层层传参，而是通过 `ForwardContext` 传递给底层 Attention 层？
- `LinearBase` 如何通过 `QuantMethod`（`LinearMethodBase`）把上层模型代码与 FP16 / FP8 / W4A16 等底层 Kernel 解耦？
- `execute_model()` 为什么先返回 `None` 再走 `sample_tokens()`，整个执行链路中哪些位置会触发隐式 CPU–GPU 同步？

[源码纵览](../00-Overview.md) · [上一章：Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) · [下一章：Attention Backend](../07-Attention-Backend/README.md)
