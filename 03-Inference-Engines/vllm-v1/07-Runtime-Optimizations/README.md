# 07 · Runtime Optimizations

**怎样在基础执行语义上减少 CPU 调度开销、实现多批在途与 CPU–GPU 异步重叠？**

状态：聚焦异步调度核心（`batch_queue` 已有正文，`AsyncScheduler` 已有概览）；CUDA Graph / `torch.compile` 与投机采样原理已归入 [02 · LLM & GPU Systems](../../../02-LLM-and-GPU-Systems/README.md)，不再在本章重复展开。

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | 01–06 的基础执行链路与启用的异步/多批配置（`max_concurrent_batches`、`async_scheduling`） |
| 输出 | 多批在途配对结算时序、异步占位进度与等价输出结果 |
| 本章负责 | 多批在途的 `batch_queue` 计划/Future 配对与收取时机；`AsyncScheduler` 的输出占位与结算契约 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 同步 `step` 与核心驱动 | [02 · Engine Core](../02-Engine-Core/README.md) |
| 基础预算、队列、结果更新与判停 | [03 · Scheduler](../03-Scheduler/README.md) |
| Persistent Batch、输入张量与两阶段采样交接 | [06 · Model Execution](../06-Model-Execution/README.md) |
| CUDA Graph / `torch.compile` 与投机采样原理 | [02 · LLM & GPU Systems](../../../02-LLM-and-GPU-Systems/README.md) |
| 多卡并行与集群级协同 | [04 · Distributed & Networking](../../../04-Distributed-and-Networking/README.md) |

## 2. 篇目目录

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [Batch Queue 与多批在途](Core-Modules/01-Batch-Queue.md) | `step_with_batch_queue` 如何把 `(future, scheduler_output)` 配对入队并控制阻塞收取时机 |
| 02 | [异步调度与输出占位](Core-Modules/02-Async-Scheduling.md) | `AsyncScheduler` 在真实 token 未返回前如何通过 `num_output_placeholders` 继续推进下一轮调度 |

[源码纵览](../00-Overview.md) · [上一章：Model Execution](../06-Model-Execution/README.md) · [返回模块索引](../README.md)
