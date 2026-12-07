---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 01-Inference-Entry
done: false
---

# 04 · LLMEngine 与核心边界

## 1. 核心问题与设计动机

入口侧已将渲染、校验、输出解码和核心通信拆成独立组件，必须有一个协调层守住三条关键不变量：多进程下核心可能微秒级返回首轮输出，因此入口状态必须先于核心提交完成登记；输出侧命中停止字符串时核心并不知情，必须立刻把取消指令回传核心；外部按外部 ID 发起取消时，入口状态与核心执行必须协同收尾。

`LLMEngine` 正是串联入口三件套与 `EngineCoreClient` 的总控边界。本篇承接 `add_request`/`step`/`abort_request` 调用，止于 `EngineCoreClient` 接口契约；客户端内部通信与后台进程循环归属第 02 章，输出解码实现归第 05 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [llm_engine.py](../../../../repos/vllm/vllm/v1/engine/llm_engine.py) | `LLMEngine` | `__init__`、`add_request`、`step`、`has_unfinished_requests`、`abort_request` |
| [core_client.py](../../../../repos/vllm/vllm/v1/engine/core_client.py) | `EngineCoreClient` | 隔离同进程/多进程核心通信的三接口契约 |
| [parallel_sampling.py](../../../../repos/vllm/vllm/v1/engine/parallel_sampling.py) | `ParentRequest` | `n > 1` 多候选请求的子请求扇出与结果聚合 |

| `EngineCoreClient` 契约 | 输入 | 入口获得的语义保证 |
| --- | --- | --- |
| `add_request` | `EngineCoreRequest` | 请求已投递给核心，后续增量通过 `get_output` 回收 |
| `get_output` | 无 | 取回一批 `EngineCoreOutputs`（可能含多条请求增量，也可能暂无用户输出） |
| `abort_requests` | 内部请求 ID 列表 | 通知核心中止对应请求并释放计算/KV 资源 |

## 3. 主干机制与关键代码

### 3.1 提交请求必须严守“分配内部 ID → 登记 RequestState → 投递核心”顺序

`LLMEngine.__init__` 依次装配 `renderer`、`InputProcessor`、`OutputProcessor` 与 `self.engine_core`（即 `EngineCoreClient` 实例）。进入 `add_request()` 后，经 `process_inputs()` 构造请求并提取 `prompt_text`，随即调用 `assign_request_id()` 拿到内部 ID，并切换到克隆补全后的 `request.params`。之后**先向 `output_processor` 登记 `RequestState`，再调用 `self.engine_core.add_request()`**；若 `n > 1`，则通过 `ParentRequest` 扇出 `n` 条子请求，每条同样严守“先登记、后提交”。

```python
# 文件：vllm/v1/engine/llm_engine.py
# 类：LLMEngine
# 函数：add_request
# 源码范围：L263–L277（连续节选）
self.input_processor.assign_request_id(request)

req_id = request.request_id

# Use cloned params that may have been updated in process_inputs()
params = request.params

n = params.n if isinstance(params, SamplingParams) else 1

if n == 1:
    # Make a new RequestState and queue.
    self.output_processor.add_request(request, prompt_text, None, 0)
    # Add the request to EngineCore.
    self.engine_core.add_request(request)
    return req_id
```

### 3.2 入口 step 串联“取核心增量 → 入口解码 → 立即回传停止串取消”

`LLMEngine.step()` 先从 `self.engine_core.get_output()` 拿到一批 `EngineCoreOutputs`，交给 `output_processor.process_outputs()` 完成解码、停止字符串判断与结果组装；紧接着**立即把输出侧触发早停的 `processed_outputs.reqs_to_abort` 通过 `abort_requests()` 发回核心**，最后记录统计并返回 `request_outputs`。

```python
# 文件：vllm/v1/engine/llm_engine.py
# 类：LLMEngine
# 函数：step
# 源码范围：L307–L318（连续节选）
with record_function_or_nullcontext("llm_engine step: process_outputs"):
    iteration_stats = IterationStats() if self.log_stats else None
    processed_outputs = self.output_processor.process_outputs(
        outputs.outputs,
        engine_core_timestamp=outputs.timestamp,
        iteration_stats=iteration_stats,
    )
    self.output_processor.update_scheduler_stats(outputs.scheduler_stats)

# 3) Abort any reqs that finished due to stop strings.
with record_function_or_nullcontext("llm_engine step: abort_requests"):
    self.engine_core.abort_requests(processed_outputs.reqs_to_abort)
```

### 3.3 外部取消始终先清入口状态并翻译 ID，再通知核心释放资源

无论是用户主动取消还是离线提交异常回滚，`abort_request()` 均先调用 `output_processor.abort_requests(request_ids, internal)` 清理入口状态表并统一转换为内部 ID，再通过 `engine_core.abort_requests()` 转发给核心。

```python
# 文件：vllm/v1/engine/llm_engine.py
# 类：LLMEngine
# 函数：abort_request
# 源码范围：L212–L216（连续节选）
def abort_request(self, request_ids: list[str], internal: bool = False) -> None:
    """Remove request_ids from EngineCore and Detokenizer."""

    request_ids = self.output_processor.abort_requests(request_ids, internal)
    self.engine_core.abort_requests(request_ids)
```

## 4. 容易误解的点

- **`self.engine_core` 实际是 `EngineCoreClient` 而非 `EngineCore`**：不要被属性名误导为“核心一定在同进程同步执行”；底层究竟是直调还是 ZMQ 独立进程完全由客户端封装。
- **`LLMEngine.step()` 与核心 `step()`、单请求生成 1 个 token 均无一一对应关系**：入口一次 `step()` 可能一次性消费多条请求的增量，也可能在 `FINAL_ONLY` 下返回空列表。
- **`has_unfinished_requests()` 查询的是入口 `OutputProcessor` 而非核心调度器**：入口凭本地活跃 `RequestState` 数量判断是否继续循环，避免不必要的跨进程查询。
- **初始化末尾主动调用 `reset_mm_cache()`（L141）**：用来清空启动预热阶段产生的 dummy 多模态缓存，避免无谓常驻内存。

## 5. 性能视角与自测

- **以极简契约解耦入口与核心是高吞吐架构的分水岭**：`LLMEngine` 承接了所有重型 Python 状态（`RequestState`、词表解码、统计日志、`ParentRequest` 聚合），跨过 `EngineCoreClient` 边界的只有紧凑的 `EngineCoreRequest` 和整型 token 增量，既最小化跨进程 IPC 序列化开销，又把 CPU 编解码与核心 GPU 调度彻底隔离开。
- **`n > 1` 扇出子请求天然享受前缀缓存复用**：核心根本不知道 `ParentRequest` 的存在——`LLMEngine` 把 `n > 1` 拆成 `n` 条共享相同 `prompt_token_ids` 的独立子请求交给核心，核心只需依靠通用的 Prefix Caching 即可自动共享 Prompt KV Cache，零额外复杂度。
- **停止字符串异步回传取消的架构权衡**：因为核心不碰文本解码，停止字符串只能在 `LLMEngine.step()` 中发现再发 `ABORT` 回核心；在多进程模式下，核心可能已经提前多跑了 1～2 步 Decode 才收到中止消息——这是用极少量的尾部多算换取核心全程零分词开销的经典系统权衡。

**自测思考：**
1. 如果把 `add_request()` 里 `output_processor.add_request` 和 `engine_core.add_request` 的两行顺序对调，在多进程模式下会发生什么竞态问题？
2. 为什么 `LLMEngine.add_request()` 在 `assign_request_id` 之后要显式写 `params = request.params`，而不是继续使用入参 `params`？
3. 在多进程模式下，入口命中停止字符串后发出的 `abort_requests` 为什么允许存在 1～2 步的延迟，它不会导致用户看到多余文本的原因是什么？

> [!note]- 参考答案
>
> 1. **首轮输出被静默丢弃**：多进程下 `engine_core.add_request` 发完消息后，后台核心可能极快完成首步并把增量塞回输出通道；若另一协程/线程恰好先消费了这批输出，而 `output_processor.request_states` 里还没登记该内部 ID，`process_outputs` 会误以为是已取消请求的迟到输出直接 `continue` 丢弃。
>
> 2. **避免读到未补全的原始参数对象**：`InputProcessor.process_inputs()` 克隆了参数并补全了 `max_tokens`、EOS、停止 token 等执行字段，结果保存在 `request.params` 上；入参 `params` 仍是用户原始对象，继续使用它会丢失补全结果或受外部修改影响。
>
> 3. **入口已即时清理状态并丢弃迟到增量**：入口检测到停止字符串的那一步，已经截断展示文本、返回带 `finished=True` 的 `RequestOutput` 并从 `request_states` 删除了该请求；之后核心即便多算了 1～2 步发回迟到 `EngineCoreOutput`，入口因查不到 `req_state` 会直接跳过，绝不会漏给用户。

[章节目录](../README.md) · [上一篇：InputProcessor 与请求构造](03-InputProcessor-and-EngineCoreRequest.md) · [下一篇：输出处理与文本还原](05-OutputProcessor-and-Detokenization.md)
