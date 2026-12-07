---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 02-Engine-Core
done: false
---

# 02 · Request 与请求接收

## 1. 核心问题与设计动机

入口层传来的 `EngineCoreRequest` 是面向序列化传输的只读载荷，而调度器需要的是带状态字段、前缀块哈希和语法编译句柄的可变 `Request` 对象。如果把对象构造、多模态特征查重和结构化输出语法初始化都塞进核心主循环，每当突发流量涌入时，CPU 预处理开销就会直接阻塞正在运行的 GPU decode 步长。

因此核心将请求接纳拆成“无锁前置转换（`preprocess_add_request`）”与“校验入队（`add_request`）”两段。本篇以 `EngineCoreRequest` 为输入，止于调用 `Scheduler.add_request(request)`；`Request` 内部状态字段与调度队列归属 03。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore.preprocess_add_request` | 查重多模态缓存、构造 `Request`、异步启动语法编译 |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore.add_request` | 校验请求契约与传输配置，转交调度器并处理即时中止 |

| 数据对象 | 职责与流向 |
| --- | --- |
| `EngineCoreRequest` | 入口已编码好的只读提交载荷（含内部 ID、prompt tokens、采样参数等） |
| `Request` | 转换工厂产出的核心可变对象，供调度器维护进度与块账本 |
| `request_block_hasher` | 核心启动时生成的块哈希计算器，转换时注入 `Request` 供前缀复用 |
| `request_wave` | 随请求透传的数据并行波次标记（单核心路径透传保留） |

## 3. 主干机制与关键代码

### 3.1 把 Request 构造与语法初始化独立出来，使预处理能与 GPU 前向并行

`preprocess_add_request()` 只读写当前请求及线程独占的 `mm_receiver_cache`，不触碰任何共享调度表：先复原/查重多模态特征，再通过 `Request.from_engine_core_request` 注入 `request_block_hasher` 构造 `Request`，若启用结构化输出则立即触发异步 `grammar_init`。正因无共享写竞争，多进程模式下它可以安全下沉到输入 I/O 线程，与主线程的 GPU 前向完全并发。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：preprocess_add_request
# 源码范围：L978–L991（连续节选）
if self.mm_receiver_cache is not None and request.mm_features:
    request.mm_features = self.mm_receiver_cache.get_and_update_features(
        request.mm_features
    )

req = Request.from_engine_core_request(request, self.request_block_hasher)
if req.use_structured_output:
    # Note on thread safety: no race condition.
    # `grammar_init` is only invoked in input processing thread. For
    # `structured_output_manager`, each request is independent and
    # grammar compilation is async. Scheduler always checks grammar
    # compilation status before scheduling request.
    self.structured_output_manager.grammar_init(req)
return req, request.current_wave
```

### 3.2 核心接纳仅守住契约校验与转交，并将预中止请求立即兜底

进入主线程后，`EngineCore.add_request()` 先做四项轻量防御校验，再将 `Request` 交给 `self.scheduler.add_request(request)`：

| 校验项 | 动作 |
| --- | --- |
| `request.request_id` 非 `str` | 直接抛出 `TypeError`，阻断非法键进入调度表 |
| `pooling_params.task` 不受支持 | 抛出 `ValueError`，拒绝不匹配的池化任务 |
| 携带 `kv_transfer_params` / `ec_transfer_params` 但未配置对应 connector | 打 warning 降级关闭传输，不中断请求 |
| `request.abort_immediately` 为真 | 入队后立即补调 `abort_requests`，确保触发 connector 清理钩子 |

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：add_request
# 源码范围：L479–L483（连续节选）
self.scheduler.add_request(request)
if request.abort_immediately:
    # Immediately abort so the connector's request_finished hook runs
    # to free any pre-admission KV-transfer resources.
    self.abort_requests([request.request_id])
```

## 4. 容易误解的点

- **核心接收成功 ≠ 立即上 GPU 执行**：`add_request()` 只负责把对象交给调度器登记；该请求何时分到 KV 块与 token 计算预算完全取决于后续调度轮次。
- **核心绝不重新分词，也不重新分配内部 ID**：入口生成的 `request_id` 与 `prompt_token_ids` 原样沿用；`request_block_hasher` 虽在此注入 `Request`，但真正的前缀块匹配在调度阶段发生。
- **`preprocess_add_request` 的执行线程随部署模式变化**：同进程 `InprocClient` 由调用线程同步串行执行；多进程 `EngineCoreProc` 由输入 socket 线程解码完 ZMQ 消息后立刻执行，再把产出的 `(Request, wave)` 放入 `input_queue`。
- **`abort_immediately` 仍要先入调度器再中止**：这样做是为了复用统一的状态机与 `request_finished` 回调路径，避免维护一套独立的预接纳资源清理逻辑。

## 5. 性能视角与自测

- **将 CPU 预处理移出主循环保护 TPOT**：在长 Prompt 前缀哈希计算、多模态特征查重和 JSON Schema 语法编译并存的场景下，单条请求的 `preprocess_add_request` 耗时可达毫秒级。将其前置到输入线程异步执行，可在 GPU 跑当前批次的同时把新请求准备好，显著平滑高并发到达时的 Decode 延迟抖动。
- **接收侧多模态缓存削减跨进程冗余拷贝**：`mm_receiver_cache.get_and_update_features()` 在输入线程按特征哈希复用已收到的多模态数据，避免多轮对话或重复图像反复经 ZMQ 传输和重建张量。
- **双对象分离削减跨进程 IPC 载荷**：`EngineCoreRequest` 是紧凑的 `msgspec.Struct`，只承载跨进程必要字段；核心侧再膨胀出运行态 `Request`，既降低了序列化体积，又彻底阻断了前端代码意外篡改调度内部状态的风险。

**自测思考：**
1. 如果把 `preprocess_add_request` 合并回 `EngineCore.add_request` 在主线程里执行，当一次性涌入 64 条带结构化输出约束的新请求时，对正在进行的 Decode 请求会产生什么直接影响？
2. 为什么 `grammar_init(req)` 可以在输入线程安全调用，而 `self.scheduler.add_request(req)` 必须留在主循环单线程执行？
3. 如果某条请求已经标记 `abort_immediately=True`，为什么还要先走一遍 `scheduler.add_request` 再立即 `abort_requests`，而不是直接丢弃？

> [!note]- 参考答案
>
> 1. **引发严重的 TPOT 长尾毛刺**：主循环在每轮 `step_fn()` 间隙同步排空 `input_queue`，若 64 条请求的 `Request` 构造、长前缀块哈希计算、多模态缓存查重与语法初始化全挤在主线程串行执行，会阻塞下一次 GPU 前向下发数十毫秒，导致所有正在 Decode 的请求停顿掉帧。
>
> 2. **无共享可变状态竞争 vs 强状态一致性**：`grammar_init(req)` 针对每条请求独立发起异步语法编译，不修改调度器的队列或请求总表（调度器只在后续轮次只读检查编译完成状态）；而 `scheduler.add_request(req)` 会修改 `self.requests`、`self.waiting` / `skipped_waiting` 等共享核心数据结构，留在单线程主循环可免去细粒度锁开销与竞态隐患。
>
> 3. **复用统一退场钩子防前置资源泄漏**：带有 `abort_immediately` 的请求往往在预接纳阶段（如 KV Transfer）已分配了外部 connector 资源；先入调度器再立刻走标准 `abort_requests()` → `finish_requests()` → `_free_request()`，能保证统一触发 connector 的 `request_finished` 清理回调，避免额外维护分叉清理路径。

[章节目录](../README.md) · [上一篇：EngineCore 与初始化](01-EngineCore-and-Initialization.md) · [下一篇：Step 与执行闭环](03-Step-and-Execution-Loop.md)
