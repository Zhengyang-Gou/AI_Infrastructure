---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 02-Engine-Core
done: false
---

# Engine Core Overview

**EngineCore 是 vLLM V1 的控制面编排中枢。** 它向上通过 `EngineCoreClient` 隔离前端 CPU 预处理与文本编解码，向下通过数据契约串联 `Scheduler` 与 `Executor`，用独立进程循环保证 GPU 持续满载。

## 1. 组件协作与数据契约

```text
入口侧（01：LLMEngine / AsyncLLM）
    │ EngineCoreRequest / 内部取消 ID
    ▼
EngineCoreClient（InprocClient 或 SyncMPClient）
    │ 直接调用 或 ZMQ IPC + 三队列流水
    ▼
EngineCore / EngineCoreProc
    ├─ scheduler：管理请求、生成计划、消费结果并输出增量
    ├─ model_executor：接收计划、下发 GPU 前向与采样
    └─ structured_output_manager：管理结构化输出的语法状态
    │ EngineCoreOutputs（按 client_index 分组）
    ▲
返回入口侧解码并组装 RequestOutput
```

| 契约对象 | 生产方 → 消费方 | 承载职责 |
| --- | --- | --- |
| `EngineCoreRequest` | 入口 → 核心 | 面向跨进程传输的只读请求载荷（内部 ID、token 列表、采样参数） |
| `Request` | 核心预处理 → `Scheduler` | 携带运行状态、前缀哈希器与语法句柄的核心可变对象 |
| `SchedulerOutput` | `Scheduler` → `Executor` & `Scheduler` | 本轮执行计划：参与请求、逐请求计算 token 数与 KV 块指令 |
| `ModelRunnerOutput` | `Executor` → `Scheduler` | GPU 执行返回的紧凑结果（采样 token ID 映射等） |
| `EngineCoreOutputs` | `Scheduler` → 客户端 | 交回入口的增量 token、完成标记与统计信息 |

## 2. 两条主干链路：初始化依赖与同步执行闭环

### 2.1 启动初始化：先硬件实测，后逻辑建模

```text
构造 model_executor（加载模型）
    → _initialize_kv_caches（收规格 → 显存探测 → 算配置 → 分配 KV 张量与编译预热）
    → 创建 structured_output_manager 与 scheduler（注入最终 KVCacheConfig）
    → 初始化 batch_queue / request_block_hasher / aborts_queue，绑定 step_fn
    → freeze_gc_heap + enable_envs_cache（压低运行期抖动）
```

核心严守“先物理后逻辑”：只有先测出扣除权重和峰值激活后的可用显存，算出实际 `num_gpu_blocks`（必要时回写收缩后的 `max_model_len`），调度器才能以确定的容量边界启动。

### 2.2 单轮同步闭环：计划与结果严格配对

```text
has_requests() 检查
    → schedule()：产出本轮计划 P（SchedulerOutput）
    → execute_model(P, non_block=True)：异步下发 GPU，返回 Future
    → get_grammar_bitmask(P)：借 GPU 执行窗口在 CPU 计算语法位掩码
    → future.result()；为 None 时调用 sample_tokens()：取得结果 R（ModelRunnerOutput）
    → _process_aborts_queue()：消费执行期间到达的取消，拦截已废止请求
    → update_from_output(P, R)：将同轮 P 与 R 配对写回，返回核心输出 O
    → post_step(model_executed)：执行后置钩子（如非异步下的 draft token 回填）
```

## 3. 两种驱动模式：拉动式 vs 独立后台循环

| 维度 | 同进程 `InprocClient` | 独立进程 `SyncMPClient` + `EngineCoreProc` |
| --- | --- | --- |
| 谁推进核心 | 入口调 `get_output()` 时被动触发 `step_fn()` | 后台主循环 `run_busy_loop()` 主动连续驱动 |
| 请求预处理位置 | 调用线程串行执行 `preprocess_add_request` | 核心输入线程解码后并发构造 `Request`，与 GPU 前向重叠 |
| 取消处理 | 同步直调 `abort_requests` | 写入 `aborts_queue` 与 `input_queue` 双队列，兼顾及时与有序 |
| 适用场景 | 单元测试、低开销本地调试 | 生产推理与高并发离线批量（隔离 Python GIL 与前端 CPU 抖动） |

## 4. 必须分清的四组概念

- **`EngineCoreRequest` vs `Request`**：前者是入口传来的紧凑只读传输结构，后者是核心预处理后交由 `Scheduler` 持有、附带前缀哈希器与运行进度的可变状态对象。
- **核心接收成功 vs 请求开始执行**：`add_request()` 返回只说明调度器已登记该请求；何时获得 KV 块与计算配额取决于后续轮次的调度决策。
- **`execute_model(..., non_block=True)` vs 多批异步重叠**：同步 `step()` 下紧随其后的 `future.result()` 仍会阻塞本轮，这里的非阻塞仅用于隐藏同一轮内的 `get_grammar_bitmask()` CPU 开销。
- **外部取消指令 vs 中断 GPU 计算**：取消不会打断已在 GPU 上运行的 CUDA Kernel，而是通过在结果写回前拦截（`_process_aborts_queue`）阻止已废止请求进入下一轮并尽早归还 KV 引用。

## 5. 核心设计取舍与性能心智模型

1. **为什么将核心抽成独立进程**：Tokenizer、Detokenizer、流式停止串匹配与 API 层均为 CPU 密集且争抢 Python GIL 的任务；将 `EngineCoreProc` 独立出来，使调度与 GPU 下发独占进程主线程，显著降低 TPOT 抖动。
2. **为什么 `SchedulerOutput` 既要传给执行器、又要传回更新接口**：执行侧仅回传紧凑的采样结果以削减 IPC 与显存拷回开销，调度器必须凭同一份计划 P 对齐各请求本轮推进的 token 数量。
3. **为什么同步 `step()` 留出 `step_fn` 与 `post_step` 扩展位**：同步 `step()` 虽然对 `execute_model` 传了 `non_block=True`，但几行后仍要等待 `future.result()`，存在 CPU 调度空泡；静态绑定 `step_fn` 让系统在启用多批队列或异步调度（09）时能够无缝切换，不改动驱动层。

## 6. 阅读路线

按顺序深入：[01 初始化](Core-Modules/01-EngineCore-and-Initialization.md) → [02 请求接收](Core-Modules/02-Request-and-Admission.md) → [03 执行闭环](Core-Modules/03-Step-and-Execution-Loop.md) → [04 客户端与进程循环](Core-Modules/04-Core-Client-and-Process-Loop.md) → [05 完成与取消](Core-Modules/05-Completion-and-Abort.md)。

[章节目录](README.md) · [开始阅读 Core 01](Core-Modules/01-EngineCore-and-Initialization.md)
