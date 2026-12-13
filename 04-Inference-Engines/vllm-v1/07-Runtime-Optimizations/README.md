# 07 · Runtime Optimizations

**怎样在基础执行语义上隐藏 CPU 调度开销、处理异步抢占竞态，并让投机采样高效落地调度器？**

状态：已完成 `batch_queue`、异步调度与抢占 Stale Output、投机采样调度（含 Full CUDA Graph 对齐与 Dynamic SD）三篇源码正文；CUDA Graph / `torch.compile` 与投机采样数学证明已归入 [02 · LLM & Hardware](../../../02-LLM-and-Hardware/README.md) 与 [03 · Kernels & Optimization](../../../03-Kernels-and-Optimization/README.md)，不再在本章重复展开。

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | 01–06 的基础执行链路与启用的异步/多批配置（`max_concurrent_batches`、`async_scheduling`） |
| 输出 | 多批在途配对结算时序、异步占位进度与等价输出结果 |
| 本章负责 | 多批在途的 `batch_queue` 计划/Future 配对与收取时机；`AsyncScheduler` 输出占位与抢占 Stale Output 状态机；投机采样的调度预留、`pad_spec_decode`、Dynamic SD 与拒绝回滚 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 同步 `step` 与核心驱动 | [02 · Engine Core](../02-Engine-Core/README.md) |
| 基础预算、队列、结果更新与判停 | [03 · Scheduler](../03-Scheduler/README.md) |
| Persistent Batch、输入张量与两阶段采样交接 | [06 · Model Execution](../06-Model-Execution/README.md) |
| CUDA Graph / `torch.compile` 与投机采样原理 | [02 · LLM & Hardware](../../../02-LLM-and-Hardware/README.md) / [03 · Kernels & Optimization](../../../03-Kernels-and-Optimization/README.md) |
| 多卡并行与集群级协同 | [05 · Distributed & PD Serving](../../../05-Distributed-and-PD-Serving/README.md) |

## 2. 篇目目录

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [Batch Queue 与多批在途](Core-Modules/01-Batch-Queue.md) | `step_with_batch_queue` 如何把 `(future, scheduler_output)` 配对入队并控制阻塞收取时机 |
| 02 | [异步调度、输出占位与抢占 Stale Output](Core-Modules/02-Async-Scheduling.md) | `AsyncScheduler` 输出占位、达 `max_tokens` 提前停排、PP 节拍门控与抢占陈旧输出状态机 |
| 03 | [投机采样调度、CUDA Graph 对齐与动态 K](Core-Modules/03-Speculative-Decoding-Scheduling.md) | Lookahead 槽位预留、Uniform Decode `pad_spec_decode`、Dynamic SD 查表与拒绝回滚 |

[源码纵览](../00-Overview.md) · [上一章：Model Execution](../06-Model-Execution/README.md) · [返回模块索引](../README.md)
