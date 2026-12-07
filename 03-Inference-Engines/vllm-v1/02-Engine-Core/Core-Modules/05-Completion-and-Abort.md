---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 02-Engine-Core
done: false
---

# 05 · 完成与取消的核心交接

## 1. 核心问题与设计动机

请求的正常完成由调度器在结果写回时判定，核心只需透传结果；但外部取消（客户端断连、入口命中停止字符串）常在 GPU 正在运行当前批次时突然到达。如果取消只排在普通 `input_queue` 尾部，就要等到本轮写回甚至多条新请求之后才生效；而如果取消只走插队快车道，又可能抢跑在尚未出队的 `ADD` 之前导致取消落空、请求泄漏。

核心通过**双队列写入 + 写回前批量拦截 + 调度器幂等中止**同时解决“低延迟截断”与“因果不丢消息”两个矛盾。本篇承接调度器返回的完成标记与入口发来的内部取消 ID，止于交付 `EngineCoreOutputs` 与调用 `Scheduler.finish_requests`；判停逻辑、KV 安全回收与入口清理分属 03、04、01。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore.abort_requests` | 统一将取消 ID 以 `FINISHED_ABORTED` 转交调度器 |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore._process_aborts_queue` | 在 `update_from_output` 前排空并批量执行在途取消 |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCoreProc.process_input_sockets` | 输入线程解码 `ABORT` 并双写 `aborts_queue` 与 `input_queue` |

| 关键机制 / 状态 | 角色 |
| --- | --- |
| `EngineCoreOutputs` | 携带调度器产出的正常完成标记，核心直接透传给客户端 |
| `RequestStatus.FINISHED_ABORTED` | 外部取消交给 `Scheduler.finish_requests` 的统一终止状态 |
| `aborts_queue` | 执行期间的取消快速通道，供本轮结果写回前立即拦截 |
| `input_queue` | 保持 `ADD`/`ABORT` 严格 FIFO 顺序的兜底通道 |

## 3. 主干机制与关键代码

### 3.1 正常完成直接透传，外部取消统一转为 FINISHED_ABORTED 交给调度器

核心本身不重复做结束条件判断：`update_from_output()` 返回的 `EngineCoreOutputs` 已包含调度器生成的结束原因，核心将其交付客户端即可。外部取消到达时，无论来自同进程直调还是多进程消息，最终都收口到 `abort_requests()`，调用 `self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)`。

### 3.2 多进程 ABORT 同时写入双队列，在写回前批量聚合拦截

输入线程收到 `ABORT` 时，**先写入 `aborts_queue`，再同样推入 `input_queue`**。前者让主线程在 GPU 前向刚返回、`update_from_output()` 尚未执行前就能通过 `_process_aborts_queue()` 一次性聚合全部待取消 ID 并立刻中止；后者保证即便 `ABORT` 抢先于仍在 `input_queue` 排队的 `ADD`，稍后主循环按序消费 `input_queue` 时仍能再次触发取消——因为调度器的 `finish_requests` 是幂等的。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCoreProc
# 函数：process_input_sockets
# 源码范围：L1730–L1741（连续节选）
else:
    request = generic_decoder.decode(data_frames)

    if request_type == EngineCoreRequestType.ABORT:
        # Aborts are added to *both* queues, allows us to eagerly
        # process aborts while also ensuring ordering in the input
        # queue to avoid leaking requests. This is ok because
        # aborting in the scheduler is idempotent.
        self.aborts_queue.put_nowait(request)

# Push to input queue for core busy loop.
self.input_queue.put_nowait((request_type, request))
```

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：_process_aborts_queue
# 源码范围：L741–L749（连续节选）
def _process_aborts_queue(self):
    if not self.aborts_queue.empty():
        request_ids = []
        while not self.aborts_queue.empty():
            ids = self.aborts_queue.get_nowait()
            # Should be a list here, but also handle string just in case.
            request_ids.extend((ids,) if isinstance(ids, str) else ids)
        # More efficient to abort all as a single batch.
        self.abort_requests(request_ids)
```

## 4. 避坑点与竞态兜底推演

当某请求 `req_X` 刚提交就被立刻取消（`ADD` 与 `ABORT` 紧挨到达），双队列如何防止泄漏：

```text
T1（GPU 正在跑其他请求）：输入线程将 (ADD, req_X) 推入 input_queue
T2（GPU 仍在运行）      ：输入线程收到 (ABORT, [req_X])，同时写入 aborts_queue 与 input_queue
T3（本轮 GPU 返回）     ：_process_aborts_queue() 先取到 req_X 并调 finish_requests（此时调度器尚无 req_X，安全忽略）
T4（下一轮排空输入）    ：_process_input_queue() 按 FIFO 先执行 ADD(req_X)，再执行 ABORT([req_X])，精准兜底中止
```

**容易误解的点：**
- **取消不会中断已在 GPU 上执行的 CUDA Kernel**：已经下发到 GPU 的当前批次仍会跑完，拦截发生在结果写回之前，防止被取消请求继续占用下一轮算力与显存。
- **核心空闲时会直接清空 `aborts_queue`**：`_process_input_queue()` 发现无工作且 `input_queue` 为空时会清空 `aborts_queue`（L1413–L1414），不会丢消息，因为所有取消均在 `input_queue` 留有副本。
- **取消路径只认内部 `request_id`**：外部请求 ID 到内部 ID 的映射已在入口层完成，核心只按内部 ID 批量转交。

## 5. 性能视角与自测

- **在 `update_from_output` 前拦截，提前一轮释放 KV 与计算槽位**：如果在写回之后才处理取消，被取消请求不仅会多经历一次无意义的输出组装与跨进程序列化，还会拖延 KV 块引用释放；高显存压力下提前一轮归还块，可直接减少其他正常请求被抢占的概率。
- **批量聚合取消抵御客户端断连风暴**：`_process_aborts_queue()` 排空队列并将多条取消合并为单次 `abort_requests(request_ids)`，避免高并发超时批量断连时反复进出调度器内部结构带来的锁与遍历开销。
- **为什么选择“逻辑拦截 + 下轮剔除”而非强行中断 GPU 计算**：GPU 上同批次请求以矩阵/融合算子联合执行，中途剥离单条请求既缺乏硬件细粒度抢占支持，重排开销也远超跑完当前几毫秒的 Decode 步长。

**自测思考：**
1. 如果去掉 `input_queue` 中的那份 `ABORT`（只写 `aborts_queue`），在什么具体时序下会导致一条已取消的请求永久泄漏并跑满 `max_tokens`？
2. 如果反过来只写 `input_queue`（去掉 `aborts_queue`），当客户端在某条长序列 Prefill 期间主动断连时，会产生哪些不必要的浪费？
3. 为什么双队列设计必须以“`Scheduler.finish_requests` 具备幂等性”为前提？

> [!note]- 参考答案
>
> 1. **`ADD` 尚在 `input_queue` 排队、`ABORT` 抢跑消费时**：当 GPU 正在跑其他请求期间，某新请求的 `ADD` 先进入 `input_queue`，紧接着其 `ABORT` 到达并只写入 `aborts_queue`。本轮 GPU 返回后，`_process_aborts_queue()` 率先取出该 ID 调 `finish_requests`——但此时请求尚未进入调度器，取消被忽略并消费掉；下一轮 `_process_input_queue()` 取出 `ADD` 把请求正常入队，从此再无取消信号，请求会白白跑满 `max_tokens`。
>
> 2. **多浪费一轮状态更新、输出序列化与 KV 块释放延迟**：只靠 `input_queue` 时，模型返回后会先跑 `update_from_output()`，为已断连请求照常追加 token、构造 `EngineCoreOutput` 并跨进程发回前端，直到下一轮循环排空 `input_queue` 才释放其占用的大量 KV 块，在高显存压力下可能诱发其他正常请求被无辜抢占。
>
> 3. **同一取消 ID 通常会被执行两次**：大多数场景下，先由 `_process_aborts_queue()` 提前中止一次，随后下一轮 `_process_input_queue()` 读到同一份 `ABORT` 副本会再次调用 `finish_requests()`。只有 `finish_requests` 对不存在或已结束的请求安全跳过（幂等），双队列才不会报错或重复释放 KV 引用。

[章节目录](../README.md) · [上一篇：核心客户端与进程循环](04-Core-Client-and-Process-Loop.md)
