---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 07-Runtime-Optimizations
done: false
---

# 01 · Batch Queue 与多批在途

## 1. 职责与边界

本篇负责多批次在途的计划/Future 配对与收取时机，并区分 batch queue 和异步调度。基础同步 step 的调用契约已给定；本篇不重讲预算选择、KV 算法或模型前向。

输入：执行计划和异步下发返回的 Future。输出：与原计划配对的模型结果，或“尚无可返回结果”。

## 2. 启用条件

核心读取 `VllmConfig.max_concurrent_batches`；大于 1 时建立 batch queue，step_fn 选择 step_with_batch_queue。PP 与异步调度会影响并发批次数，具体拓扑归第四章分布式并行，本篇只使用最终配置值。

## 3. 计划和结果一一配对

`step_with_batch_queue()` 使用相同的调度、执行和更新接口，同时允许多个批次在途。关键是把 Future 与产生它的调度计划放在一起：

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：step_with_batch_queue
# 源码范围：L679–L687（连续节选）
if not deferred_scheduler_output:
    # Add this step's future to the queue.
    batch_queue.appendleft((future, scheduler_output, exec_future))
    if len(batch_queue) < self.batch_queue_size and (
        model_executed or self.scheduler.has_requests()
    ):
        # Don't block on next worker response unless the queue is full
        # or there are no more requests to schedule.
        return None, model_executed
```

`future` 用于取得最终的 ModelRunnerOutput，`scheduler_output` 对应本轮计划，`exec_future` 用于保留模型执行的完成或异常信息。收取较早批次时，从队列取回这一组，再调用 `update_from_output()`。

队列还能接纳工作时，一次调用可能先下发新批次并返回 `None`，稍后才收取在途结果。调用方会继续检查 Scheduler 工作和 batch queue，因此暂时没有输出不等于所有请求结束。

## 4. 与异步调度的接口边界

batch queue 接收已经形成的计划，保存计划与 Future，决定何时取得并结算结果。AsyncScheduler 提供允许后续轮次继续形成计划的请求进度；本篇不展开它的占位增减与回退。

异步进度说明集中在 [02 · 异步调度与输出占位](02-Async-Scheduling.md)。同进程/多进程只决定请求与结果如何传递，不改变本篇的计划/Future 配对契约。

## 5. 阅读检查

- 为什么 Future 必须和生成它的 SchedulerOutput 一起保存？
- 一次调用返回 None，为什么仍可能有工作在途？
- batch queue、AsyncScheduler 与同进程/多进程各自改变什么？

> [!note]- 参考答案
>
> 1. **确保多批在途时计划与结果严格配对结算**：当多个批次同时在 GPU/流水线上执行时，收取某批次 `future.result()` 得到的 `ModelRunnerOutput` 只包含紧凑采样 token，必须与当初下发该批次的那份 `SchedulerOutput` 一同传入 `update_from_output(scheduler_output, model_output)`，否则会导致请求的 token 进度与归属彻底错位。
>
> 2. **下发新批次后故意不阻塞等待，待队列满或无新工作时再收取**：只要 `len(batch_queue) < batch_queue_size` 且仍有请求可调度，`step_with_batch_queue()` 把新批次塞入队列后就立刻返回 `None` 让下一轮继续填满流水线；此时队列中正躺着尚未取回结果的在途批次，因此 `has_work()` 必须同时检查调度器与 `batch_queue`。
>
> 3. **三者处于完全正交的系统层级**：`batch_queue` 改变核心允许同时在途的批次数与 `Future`/计划配对收取时机；`AsyncScheduler` 改变调度器在上一轮结果尚未回传时如何靠输出占位（`num_output_placeholders`）提前构造下一轮计划；同进程/多进程仅改变入口与核心之间的通信与驱动方式，不改变前两者的执行契约。

[章节目录](../README.md)
