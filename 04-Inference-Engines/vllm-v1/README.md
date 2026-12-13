# vLLM 源码笔记

**先读 [00 · 源码纵览](00-Overview.md)**，认识模块关系，再按 01 → 06 阅读；07 聚焦异步调度与多批在途优化。

## 1. 固定运行配置

以下配置适用于 01–06 的普通文本主线。第 07 章另列与此处不同的异步/多批设置。

| 项目 | 设置 |
| --- | --- |
| 接口 | 离线 `LLM.generate(prompts)`，每条输入生成一个候选（`n=1`） |
| 模型 | 本地 decoder-only 普通文本模型，safetensors 权重 |
| 设备 | 单张 CUDA GPU，TP=1，PP=1 |
| 核心连接 | `VLLM_ENABLE_V1_MULTIPROCESSING=0`，使用 `InprocClient` |
| 执行器 | `UniProcExecutor` → Worker → `GPUModelRunner` |
| Model Runner | 沿 `v1/worker/gpu_model_runner.py`；选择支持该路径的模型，设置 `VLLM_USE_V2_MODEL_RUNNER=0` |
| 调度 | `async_scheduling=False`，基础 `Scheduler`，单批在途 |
| 前缀缓存 / Prompt 分块 | `enable_prefix_caching=True`、`enable_chunked_prefill=True` |
| 编译与图执行 | `enforce_eager=True` |
| 长度与预算 | `max_model_len=2048`、`max_num_batched_tokens=256`、`max_num_seqs=4` |
| 显存 | `gpu_memory_utilization=0.8`、`block_size=16` |

这些是源码阅读场景；运行时确认模型、设备与后端支持这组配置，并记录实际使用的版本。

## 2. 模块边界规则

1. **一个机制只有一个正文归属。** 以负责的对象和状态为准，不按调用链把下游实现复制到上游。
2. **跨模块只写接口。** 可保留调用点、输入、输出和本模块的调用顺序；到接口为止，不进入被调用函数的算法、字段更新或逐轮推演。
3. **总览与正文分工。** 00 串联全部模块；各章 Overview 只概览本章；Core-Modules 只展开该篇分配到的实现。
4. **推演在所属模块闭合。** 调度案例只在 03 展开，块账本只在 04 展开；入口、核心不复演调度轮次。
5. **链接用于定位。** 当前章节需要的接口契约在本页给全，不要求来回跳转才能读懂当前职责。

## 3. 模块索引与唯一归属

本目录聚焦单机核心主线，其余外围算子与跨机扩展已分别收口至第二、三章与第五章。

| 模块 | 本章负责 | 本章不展开 | 状态 |
| --- | --- | --- | --- |
| [00 · Overview](00-Overview.md) | 模块关系、启动与运行主线 | 源码、算法、数字推演 | 已完成 |
| [01 · Inference Entry](01-Inference-Entry/README.md) | 离线入口、输入转换与校验、请求 ID、输出状态、解码与停止字符串 | 客户端内部、核心循环、调度、采样算法 | Overview + 正文 5 篇 |
| [02 · Engine Core](02-Engine-Core/README.md) | 核心接收、初始化顺序、同步 step、客户端与进程循环、取消转交 | Request 进度、调度判停、KV 算法、执行器内部、批次重叠 | Overview + 正文 5 篇 |
| [03 · Scheduler](03-Scheduler/README.md) | Request 与队列、预算与接纳、抢占选择、结果更新、核心判停与请求退场 | 块池、张量准备、文本停止字符串、异步占位算法 | Overview + 正文 5 篇 |
| [04 · KV Cache Management](04-KV-Cache-Management/README.md) | 缓存布局与容量规则、块池、引用计数、前缀复用、淘汰与实际回收、混合架构与特种缓存（进阶） | 抢占谁、GPU 张量初始化过程、slot_mapping 构造、kernel | Overview + 正文 6 篇 |
| [05 · Model and Weight Loading](05-Model-and-Weight-Loading/README.md) | 模型构造、权重加载、显存探测、KV 张量初始化、基础预热 | 运行期间块管理、逐轮输入准备、图捕获与重放 | Overview + 正文 5 篇 |
| [06 · Model Execution](06-Model-Execution/README.md) | Persistent Batch 增量维护、锁页异步 H2D、`slot_mapping`、ForwardContext 与两阶段采样交接 | 调度策略、块池、底层 Attention kernel、采样算法 | Overview + 精简正文 2 篇 |
| [07 · Runtime Optimizations](07-Runtime-Optimizations/README.md) | 多批在途 `batch_queue`、`AsyncScheduler` 输出占位与抢占 Stale Output、投机采样调度（含 `pad_spec_decode` 与 Dynamic SD） | 基础调度重讲、投机数学证明、分布式拓扑、HTTP 接入 | 正文 3 篇 |

> 其余外围主题不再单开源码章：Attention 算子与 MLA 见 [03/attention-kernels](../../03-Kernels-and-Optimization/01-attention-kernels/README.md)，采样原理见 [02/Sampling](../../02-LLM-and-Hardware/01-llm-basics/01-core-concepts/05-Sampling-Strategies.md)，分布式并行与 `KVConnector` 统一归入 [05 · Distributed & PD Serving](../../05-Distributed-and-PD-Serving/README.md)。

## 4. 推演案例的归属

- **案例 A：调度与批处理 → [03 · Scheduler §6](03-Scheduler/Overview.md#6-用三条请求走完四轮)。** 在逐轮驱动中加入 B、A、C，观察预算与批次成员变化。完整条件、数字和四轮表只在 03 维护。
- **案例 B：KV 块账本 → [04 · KV Cache Management](04-KV-Cache-Management/README.md#3-案例-b块账本)。** 对照已给定的计算位置与块数，不推导调度策略；slot_mapping 构造由 06 负责。

其他篇可用最小输入演示本篇对象的变化，不重复跨模块的完整生命周期。

## 5. 源码阅读与维护约定

- 源码依据仓库内 `repos/vllm/`；源码块路径相对于这个目录。
- 每个源码块标注文件、类、函数与本地行范围；模块级函数标“类：无”。
- 节选保持连续，只调整共同缩进；示意与源码分开。
- 同一段源码只在负责的 Core-Modules 中展开；其他位置只保留接口说明。

[返回 04 · Inference Engines](../README.md)
