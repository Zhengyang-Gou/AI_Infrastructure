---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 02-Engine-Core
done: false
---

# 03 · Step 与执行闭环

## 1. 核心问题与设计动机

单轮推理需要协调三类异步或异构工作：调度器产出执行计划、GPU 执行器运行前向与采样、以及并行到达的客户端取消请求。如果计划与结果错位，或者在结果写回前未截断已取消请求，就会引发 token 归属错乱与无效显存占用。

`EngineCore.step()` 正是负责把“调度 → 执行/采样 → 消费取消 → 结果写回”编排成严格配对的同步闭环。本篇以调度器内的在途请求为输入，输出按 `client_index` 分组的 `EngineCoreOutputs` 与 `model_executed` 标记；调度策略、前向细节与多批在途归属 03、06、09。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore.step`、`post_step` | 编排单轮同步闭环及后置钩子 |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `Scheduler.schedule`、`update_from_output` | 产出执行计划、结合结果更新请求并生成核心输出 |
| [abstract.py](../../../../repos/vllm/vllm/v1/executor/abstract.py) | `Executor.execute_model`、`sample_tokens` | 下发模型前向与按需执行采样 |

| 交接数据 | 角色与边界 |
| --- | --- |
| `SchedulerOutput` | 本轮执行计划：参与请求、逐请求计算 token 数、KV 块映射与结束通知 |
| `ModelRunnerOutput` | 执行侧返回的紧凑结果：请求 ID 映射与本轮 `sampled_token_ids` |
| `EngineCoreOutput` | 单条请求的增量 token ID 与结束标记 |
| `EngineCoreOutputs` | 按客户端索引打包的一批核心输出及可选统计信息 |

## 3. 主干机制与关键代码

### 3.1 无工作即短路退出，有工作则借异步下发窗口隐藏 CPU 语法位掩码开销

`step()` 首先调用 `scheduler.has_requests()` 避免无请求时无谓进入调度。取得本轮计划 `scheduler_output` 后，以 `non_block=True` 下发 `execute_model` 拿到 `Future`，**紧接着在等待 GPU 返回的空档里于 CPU 计算 `get_grammar_bitmask`**。随后 `future.result()` 回收前向结果（同时传播执行异常）；若执行器将前向与采样拆成两阶段，此时返回 `None`，核心随即把 `grammar_output` 传入 `sample_tokens()` 拿到最终 `ModelRunnerOutput`。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：step
# 源码范围：L593–L604（连续节选）
if not self.scheduler.has_requests():
    return {}, False
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with (
    self.capture_iteration_details(scheduler_output) as iteration_details,
    self.log_error_detail(scheduler_output),
):
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
```

### 3.2 模型返回后先排空在途取消，再将同轮计划与结果配对写回

GPU 执行耗时期间，输入线程可能已经收到客户端取消指令。因此核心先调用 `_process_aborts_queue()` 截断已废止请求，再把**同一轮**的 `scheduler_output` 与 `model_output` 一起交给 `update_from_output()` 产出核心输出。返回值中的 `total_num_scheduled_tokens > 0` 告知外层驱动本轮是否真正跑了模型，供紧随其后的 `post_step(model_executed)` 决定是否执行后置逻辑（如非异步调度下的 draft token 回填）。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：step
# 源码范围：L606–L614（连续节选）
# Before processing the model output, process any aborts that happened
# during the model execution.
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
self._attach_iteration_details(engine_core_outputs, iteration_details)

return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

驱动层在取回返回值后会紧接着调用 `post_step(model_executed)`；当启用推测解码且处于同步调度模式时，由此处拉取并回填草稿 token，而在异步调度下该同步步骤被直接跳过：

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：post_step
# 源码范围：L616–L623（连续节选）
def post_step(self, model_executed: bool) -> None:
    # When using async scheduling we can't get draft token ids in advance,
    # so we update draft token ids in the worker process and don't
    # need to update draft token ids here.
    if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
        draft_token_ids = self.model_executor.take_draft_token_ids()
        if draft_token_ids is not None:
            self.scheduler.update_draft_token_ids(draft_token_ids)
```

## 4. 容易误解的点

- **`non_block=True` 在同步 `step()` 下仍会阻塞本轮**：下发几行后就调用了 `future.result()`，它只把单轮内的 `get_grammar_bitmask()` 与 GPU 前向做了重叠，并没有实现跨批次流水线重叠。
- **`model_output is None` 不是执行失败或无输出**：这是执行器把前向计算和带约束采样拆成两阶段的协议约定，遇到 `None` 必须继而调用 `sample_tokens(grammar_output)`。
- **`has_requests()` 为真不代表一定执行了模型**：当所有请求都在等待远端 KV 传输或仅剩延迟释放清理时，`total_num_scheduled_tokens` 为 0，此时 `model_executed` 返回 `False`。
- **`EngineCore.step()` 与 `LLMEngine.step()` 的返回形态完全不同**：前者返回 `(dict[int, EngineCoreOutputs], bool)`（仅含增量 token ID）；后者经由 `OutputProcessor` 解码与停止串检测后返回用户可见的 `list[RequestOutput]`。

## 5. 性能视角与自测

- **为什么同步 `step()` 仍会在相邻 GPU 批次之间留下 CPU 空泡（Bubble）**：尽管 `execute_model(..., non_block=True)` 重叠了本轮的语法位掩码计算，但 `future.result()` 强制等待 GPU 同步返回采样 token ID 后，CPU 才能执行 `update_from_output()` 和下一轮 `schedule()`。在 Decode 阶段 GPU 单步仅数毫秒时，这段串行 CPU 调度与同步开销会显著拉低 GPU 利用率。
- **为 09 异步调度与多批队列埋下的性能伏笔**：为了填平上述 CPU 空泡，09 引入了两条演进路径——`step_with_batch_queue` 让多批 `Future` 在途、延迟收取前一批结果；`async_scheduling` 则允许在上一轮采样尚未回传 CPU 时，先用占位输出启动下一轮调度，并将 draft token 更新下沉到 Worker 以跳过 `post_step` 同步。
- **为什么 `update_from_output` 必须回传 `scheduler_output`**：执行器只返回极简的 `sampled_token_ids`，避免把整批调度元数据在 Worker 与核心之间往返序列化；核心本地持有 `scheduler_output` 与结果配对，最小化了跨进程通信与显存拷回体积。

**自测思考：**
1. `step()` 里 `get_grammar_bitmask()` 为什么要插在 `execute_model(..., non_block=True)` 与 `future.result()` 之间，而不是放在 `schedule()` 之后、`execute_model()` 之前？
2. 为什么同步 `step()` 下 GPU 批大小较小、单步极快时，CPU 侧的 `schedule` + `update_from_output` 反而更容易成为端到端吞吐瓶颈？
3. 为什么 `step()` 的第二个返回值是 `scheduler_output.total_num_scheduled_tokens > 0`，而不是“只要进了分支就返回 `True`”？

> [!note]- 参考答案
>
> 1. **利用 GPU 前向窗口隐藏 CPU 位掩码计算**：`get_grammar_bitmask()` 是纯 CPU 计算且只在随后的采样阶段（`sample_tokens`）才需要；放在 `execute_model(..., non_block=True)` 之后，CPU 算位掩码的同时 GPU 已经在跑 Transformer 前向，两者并行重叠，直接省去这部分串行延迟。
>
> 2. **CPU 固定开销占比急剧放大（GPU Bubble）**：同步 `step()` 必须等 `future.result()` 返回采样结果后才能依次跑 `update_from_output()` 和下一轮 `schedule()`。当 batch 很小、GPU 单步仅耗时 1–2 ms 时，毫秒级的 Python 调度与 D2H 同步开销会占据 30%–50% 的总步长，导致 GPU 频繁空等。
>
> 3. **区分“有挂起工作”与“实际执行了模型”**：`scheduler.has_requests()` 为真时，所有请求可能都卡在等待远端 KV 传输或仅做延迟释放收尾，此时 `total_num_scheduled_tokens == 0`、模型并未产生新计算。返回精确的 `model_executed` 标志，才能让 `post_step()` 避免去拉取不存在的 draft tokens，也让 `EngineCoreProc` 在 0-token 步主动 `time.sleep(0.001)` 让出 GIL。

[章节目录](../README.md) · [上一篇：Request 与请求接收](02-Request-and-Admission.md) · [下一篇：核心客户端与进程循环](04-Core-Client-and-Process-Loop.md)
