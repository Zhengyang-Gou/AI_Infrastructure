# 03 · Scheduler

**本章回答：每轮谁执行、算多少 token，请求何时等待、抢占或结束？**

## 1. 职责边界

| 项目   | 契约                                                                                       |
| ---- | ---------------------------------------------------------------------------------------- |
| 输入   | `Request`、调度配置、KV 管理接口结果、`ModelRunnerOutput` 或外部结束指令                                     |
| 输出   | `SchedulerOutput`、更新后的 `Request`、`EngineCoreOutputs` 与资源交还指令                             |
| 本章负责 | `Request`/`RequestStatus`、双索引队列、预算裁剪、WAITING 接纳、抢占选择与重算恢复、结果更新、核心判停与请求退场                 |
| 唯一终点 | 止于 `KVCacheManager` 的 `get_computed_blocks`/`allocate_slots`/`free` 接口契约；不进入块池内部算法与执行侧前向 |

| 关联内容 | 唯一归属 |
| --- | --- |
| 核心调用顺序、客户端与后台进程循环 | [02 · Engine Core](../02-Engine-Core/README.md) |
| 前缀匹配、块池引用计数、淘汰与实际回收 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 输入张量、执行侧请求状态与模型前向 | [06 · Model Execution](../06-Model-Execution/README.md) |
| logits 与采样原理 | [02 · Sampling Strategies](../../../02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/05-Sampling-Strategies.md) |
| 文本停止字符串与入口输出状态 | [01 · Inference Entry](../01-Inference-Entry/README.md) |
| `AsyncScheduler` 输出占位与 `batch_queue` | [07 · Runtime Optimizations](../07-Runtime-Optimizations/README.md) |

## 2. 篇目与行文结构

先读 [Overview](Overview.md) 建立全局流程与四轮推演（案例 A 唯一维护于 [Overview §6](Overview.md#6-用三条请求走完四轮)），再按 01 → 05 顺序深入。每篇 Core-Modules 统一按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，跨章边界仅在本页与各篇开头交代一次。

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [Request 与调度队列](Core-Modules/01-Request-and-Queues.md) | `Request` 初始状态、`_all_token_ids` 完整历史与 `requests` + 队列双索引 |
| 02 | [Token 进度与 RUNNING 请求预算](Core-Modules/02-Token-Budget-and-Running-Schedule.md) | 统一进度差、三重预算裁剪、Chunked Prefill 混批与调度后进度前推 |
| 03 | [WAITING 接纳与连续批处理](Core-Modules/03-Waiting-Admission-and-Continuous-Batching.md) | `waiting`/`skipped_waiting` 协同、FCFS vs Priority 队列与增量计划协议 |
| 04 | [KV 接口约束、抢占选择与恢复](Core-Modules/04-KV-Constraints-and-Preemption.md) | 分配失败的不对称处理、重算抢占恢复与 `reserve_full_isl`/`watermark` 门控 |
| 05 | [结果更新、判停与请求退场](Core-Modules/05-Result-and-Completion.md) | 逐 token 判停截断、`finished_req_ids` 搭车清理与 `delay_free_blocks` 异步释放 |

## 3. 源码入口

路径相对于 `repos/vllm/`；节选标注文件、类、函数与本地精确行范围。

| 文件 | 关注内容 |
| --- | --- |
| [request.py](../../../repos/vllm/vllm/v1/request.py) | `Request`、`RequestStatus`、token 历史与进度 |
| [scheduler.py](../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `add_request`、`schedule`、`_preempt_request`、`_update_after_schedule`、`update_from_output`、`finish_requests` |
| [request_queue.py](../../../repos/vllm/vllm/v1/core/sched/request_queue.py) | `FCFSRequestQueue`、`PriorityRequestQueue` |
| [output.py](../../../repos/vllm/vllm/v1/core/sched/output.py) | `NewRequestData`、`CachedRequestData`、`SchedulerOutput` |
| [utils.py](../../../repos/vllm/vllm/v1/core/sched/utils.py) | `check_stop` |
| [配置](../../../repos/vllm/vllm/config/scheduler.py) | 预算、分块阈值、`scheduler_reserve_full_isl` 与 `watermark` |

## 4. 验收

固定配置见 [总目录 §1](../README.md#1-固定运行配置)。读完本章应能回答：

- 手算案例 A 的每轮预算、运行集合与输出增长，并解释 Chunked Prefill 如何提升单步 GPU 算术强度。
- 说明为什么调度必须“先 RUNNING、后 WAITING”，以及抢占当轮为何禁止接纳新请求。
- 对比 `FCFSRequestQueue` 与 `PriorityRequestQueue` 在复杂度、抢占受害者回滚与公平性上的差异。
- 解释为什么 vLLM V1 默认采用重算（Recompute）而非 CPU Swap，以及 `watermark` 如何压低 P99 延迟。
- 说明 `NewRequestData` / `CachedRequestData` 与 `finished_req_ids` 搭车清理如何压低跨进程通信开销。

[源码纵览](../00-Overview.md) · [下一章：KV Cache Management](../04-KV-Cache-Management/README.md)
