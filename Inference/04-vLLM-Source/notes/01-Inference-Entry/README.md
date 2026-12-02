# 01 · Inference Entry

**本章回答：用户调用如何经入口渲染、校验与 ID 映射进入核心，核心返回的增量 Token 又如何还原为最终结果？**

固定主线（decoder-only 普通文本、离线 `LLM.generate(...)`、单候选）见 [顶层 README §1](../README.md#1-固定运行配置)。

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | 用户 Prompt 与生成参数；返回方向的 `EngineCoreOutputs` |
| 输出 | 带内部 ID 的 `EngineCoreRequest` 与取消 ID；用户侧 `RequestOutput` |
| 本章负责 | 离线入口、批量编排、输入渲染与分词、合法性校验与内外 ID、入口协调、增量解码与停止字符串 |
| 唯一终点 | 止于 `EngineCoreClient` 的提交/取输出/取消契约；不进入核心进程循环、调度、KV 管理与前向采样 |

| 关联内容 | 唯一归属 |
| --- | --- |
| `EngineCoreClient` 内部实现、后台进程循环与同步 `step` | [02 · Engine Core](../02-Engine-Core/README.md) |
| 调度队列、预算控制、核心判停与请求退场 | [03 · Scheduler](../03-Scheduler/README.md) |
| KV 块池、前缀缓存与显存回收 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 模型前向、Attention 后端与采样算法 | 06–08 执行与采样章节 |
| 数据并行协调 / 在线异步 API 连接交付 | 10 分布式 / 11 在线服务 |

## 2. 篇目与行文结构

先读 [Overview](Overview.md) 建立全局数据形态与组件协作，再按 01 → 06 顺序深入。每篇 Core-Modules 统一按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，跨章与同章边界仅在本页与各篇开头交代一次。

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [LLM 与初始化](Core-Modules/01-LLM-and-Initialization.md) | 长生命周期引擎创建、组件引用共享、默认参数字典缓存与接口委托 |
| 02 | [离线推理流程编排](Core-Modules/02-Offline-Inference-Flow.md) | 批量参数广播、生成器逐条渲染提交、异常回滚与乱序结果重排 |
| 03 | [Renderer 与输入表示](Core-Modules/03-Renderer-and-EngineInput.md) | 异构输入解析、分词复用规则、字符偏移开关与 `EngineInput` 封装 |
| 04 | [InputProcessor 与请求构造](Core-Modules/04-InputProcessor-and-EngineCoreRequest.md) | 入口快速失败校验、参数克隆补全与“外部 ID + 随机后缀”内部编号 |
| 05 | [LLMEngine 与核心边界](Core-Modules/05-LLMEngine-and-Core-Boundary.md) | 先登记后提交时序、入口 `step` 闭环、客户端契约与双向取消 |
| 06 | [输出处理与文本还原](Core-Modules/06-OutputProcessor-and-Detokenization.md) | `RequestState`、$O(1)$ 增量解码、窗口化停止串检查、输出模式与取消反馈 |

## 3. 源码约定与验收

源码路径均相对于 `04-vLLM-Source/vllm/`，代码块只保留最关键的连续节选并标注精确行范围。读完本章应能回答：

- 为什么分词（Tokenize）与增量反分词（Detokenize）必须留在入口侧，而不能放进 `EngineCore`？
- 离线 `generate` 用生成器逐条渲染并提交，在多进程架构下带来了什么流水线收益？
- 外部 ID 与内部 ID 各自解决什么问题，何时替换、何时还原？
- 为什么 `FINAL_ONLY` 模式仍须每轮消费增量并执行增量解码？
- 增量解码与停止字符串检查如何把 $O(L^2)$ CPU 开销压降到 $O(L)$？

[开始阅读 Overview](Overview.md) · [下一章：Engine Core](../02-Engine-Core/README.md) · [返回总目录](../README.md)
