# 02 · Engine Core

**本章回答：EngineCore 如何编排初始化、请求接纳、执行闭环与进程驱动，将前端入口与底层执行彻底解耦？**

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | `EngineCoreRequest`、内部取消 ID、`VllmConfig` 与 `executor_class` |
| 输出 | `EngineCoreOutputs`；交给 `Scheduler` 的 `Request` 或 `FINISHED_ABORTED` 指令 |
| 本章负责 | 组件初始化顺序、请求转换与转交、同步 `step` 编排、客户端选择与后台进程循环、完成透传与双队列取消 |
| 唯一终点 | 止于 `Scheduler` / `Executor` 接口契约；不进入下游调度策略、KV 块池、模型前向与多批流水实现 |

| 关联内容 | 唯一归属 |
| --- | --- |
| `Request` 内部字段、调度队列、预算、核心判停与退场 | [03 · Scheduler](../03-Scheduler/README.md) |
| KV 容量计算、块池引用与安全回收条件 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 模型权重加载、显存探测与 GPU KV 张量初始化 | [05 · Model and Weight Loading](../05-Model-and-Weight-Loading/README.md) |
| Executor / Worker 内部、输入张量构造与前向执行 | [06 · Model Execution](../06-Model-Execution/README.md) |
| `batch_queue` 多批在途与异步调度占位 | [07 · Runtime Optimizations](../07-Runtime-Optimizations/README.md) |
| 多设备 Worker 拓扑与跨 rank 协调 | [04 · Distributed & Networking](../../../04-Distributed-and-Networking/README.md) |

## 2. 篇目与行文结构

先读 [Overview](Overview.md) 建立全局数据流与进程模型，再按 01 → 05 顺序深入。每篇 Core-Modules 均按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，跨章边界仅在本页与各篇开头交代一次。

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [EngineCore 与初始化](Core-Modules/01-EngineCore-and-Initialization.md) | 先显存探测再建调度器的依赖链、`step_fn` 静态绑定与启动期降抖 |
| 02 | [Request 与请求接收](Core-Modules/02-Request-and-Admission.md) | `preprocess_add_request` 与 `add_request` 拆分、移出关键路径的并发设计 |
| 03 | [Step 与执行闭环](Core-Modules/03-Step-and-Execution-Loop.md) | `schedule → execute/sample → abort → update` 同步闭环与异步演进伏笔 |
| 04 | [核心客户端与进程循环](Core-Modules/04-Core-Client-and-Process-Loop.md) | `InprocClient` 与 `SyncMPClient`/`EngineCoreProc` 两种驱动模型及三队列流水 |
| 05 | [完成与取消的核心交接](Core-Modules/05-Completion-and-Abort.md) | 完成标记透传、双队列取消如何兼顾及时拦截与因果顺序 |

## 3. 阅读与验收

固定主线配置见 [总目录 §1](../README.md#1-固定运行配置)。读完本章应能回答：

- 为什么必须先完成模型加载与显存探测，才能实例化 `Scheduler`？
- 为什么把 `Request` 构造拆到输入线程，而把同步 `step` 放在独立核心进程？
- `execute_model(..., non_block=True)` 在同步 `step()` 中实际隐藏了什么开销，为何仍会产生 GPU 空泡？
- 同进程 `get_output()` 与多进程 `get_output()` 在推进引擎上的本质差异是什么？
- 为什么多进程 `ABORT` 要同时写入 `aborts_queue` 和 `input_queue`？

[源码纵览](../00-Overview.md) · [下一章：Scheduler](../03-Scheduler/README.md)
