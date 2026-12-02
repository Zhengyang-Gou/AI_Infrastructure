# Inference Entry Overview

**Inference Entry 是用户代码与核心引擎之间的协议翻译与 CPU 预处理隔离层。** 它将碎片化的用户输入整理成合法的 `EngineCoreRequest`，再把核心按步吐出的增量 token ID 还原成完整文本与 `RequestOutput`，从而把 CPU 密集的文本编解码彻底挡在核心进程之外。

## 1. 组件拓扑与职责分工

```text
LLM（用户入口，持有跨调用复用的长生命周期资源）
├─ 继承 OfflineInferenceMixin：离线批量对齐、生成器提交、异常回滚与排序收集
└─ 组合 LLMEngine：入口总控，串联输入、输出与核心客户端
   ├─ renderer（BaseRenderer）：异构输入解析、分词与 EngineInput 封装
   ├─ InputProcessor：快速失败校验、参数克隆补全与内外 ID 映射
   ├─ OutputProcessor：维护 RequestState、增量解码、停止字符串与结果组装
   └─ EngineCoreClient（self.engine_core）：提交请求、拉取增量、转交取消
          │ ▲
          ▼ │  跨进程或进程内边界（详见 02 · Engine Core）
      EngineCore / EngineCoreProc
```

| 组件 | 核心职责 | 对应篇目 |
| --- | --- | --- |
| `LLM` | 汇总配置触发一次初始化，复用引擎组件引用并提供公共接口 | [01](Core-Modules/01-LLM-and-Initialization.md) |
| `OfflineInferenceMixin` | 参数广播对齐、逐条渲染提交、失败全量回滚与结果重排 | [02](Core-Modules/02-Offline-Inference-Flow.md) |
| `BaseRenderer` | 将文本/Token IDs/多模态输入统一收敛为 `EngineInput` | [03](Core-Modules/03-Renderer-and-EngineInput.md) |
| `InputProcessor` | 入口边界校验、参数隔离克隆补全、生成防碰撞内部 ID | [04](Core-Modules/04-InputProcessor-and-EngineCoreRequest.md) |
| `LLMEngine` | 严守“先登记后提交”与“取增量 → 处理 → 回传取消”闭环 | [05](Core-Modules/05-LLMEngine-and-Core-Boundary.md) |
| `OutputProcessor` / `Detokenizer` | 跨轮状态保存、$O(1)$ 增量解码、停止串截断与入口清理 | [06](Core-Modules/06-OutputProcessor-and-Detokenization.md) |

## 2. 全链路数据形态与内外 ID 演变

```text
用户 Prompt（str / dict / token list）
  ─[Renderer]──────▶ EngineInput（普通文本为 TokensInput，注入 arrival_time）
  ─[InputProcessor]▶ EngineCoreRequest（校验通过、克隆补全参数、带外部 ID）
  ─[LLMEngine]─────▶ assign_request_id（内部 ID = "{外部 ID}-{8位随机}"）
                     先登记 RequestState[内部 ID]，再交 EngineCoreClient
  ─[EngineCore]────▶ EngineCoreOutputs（多轮增量，只携带内部 ID 与新 token IDs）
  ─[OutputProcessor]▶ 增量解码 + 停止串检查 → RequestOutput（恢复外部 ID）
```

| 数据对象 | 所在边界 | 关键特征 |
| --- | --- | --- |
| `EngineInput` | Renderer → InputProcessor | 统一输入形态与 `type` 标签，仍无采样参数与请求 ID |
| `EngineCoreRequest` | 入口 → 核心 | 紧凑的 `msgspec.Struct`，适合 ZMQ 跨进程传输 |
| `RequestState` | 入口常驻内存 | 按内部 ID 索引，保存解码流、累计文本、外部 ID 与输出模式 |
| `EngineCoreOutput` | 核心 → 入口 | 单请求本轮增量（`new_token_ids` + 核心 `finish_reason`） |
| `RequestOutput` | 入口 → 用户 | 还原外部 `request_id`，包含一个或多个 `CompletionOutput` |

## 3. 两条主干流：一次初始化，多次提交与增量收集

```text
【初始化（一次）】
LLM(...) → EngineArgs → LLMEngine.from_engine_args（VllmConfig + Executor + 多进程开关）
         → 装配 renderer / InputProcessor / OutputProcessor / EngineCoreClient → renderer.warmup()

【单次 generate（复用引擎）】
提交期：对齐参数 → 生成器逐条渲染 → 设 FINAL_ONLY + 外部 ID → 校验/内部 ID → 登记 RequestState → 提交核心
        （中途任意一条失败 → 按已记录内部 ID 全量 abort 回滚）
收集期：while has_unfinished_requests():
          get_output() → process_outputs()（增量解码 + 停止串检查）→ abort_requests(reqs_to_abort)
        → 收集 finished 结果 → 按 int(外部 request_id) 恢复原始输入顺序
```

## 4. 必须分清的四组概念

- **初始化配置 vs 请求参数**：前者（`EngineArgs` → `VllmConfig`）在 `LLM(...)` 时一次性决定权重、并行与 KV 容量；后者（`SamplingParams`）仅描述单次生成的解码策略，并在入口被克隆隔离。
- **外部请求 ID vs 内部请求 ID**：入口用递增数字字符串（`"0"`, `"1"`）支持离线有序重排；核心与入口状态表统一使用拼接 8 位随机后缀的内部 ID，杜绝并发重名碰撞。
- **`LLMEngine.step()` vs 核心 `step()`**：入口 `step()` 是一轮“取核心输出 + 解码判停 + 回传取消”，多进程下与后台核心的 GPU 执行步并不严格一一对应，且 `FINAL_ONLY` 下可能返回空列表。
- **入口停止字符串 vs 核心判停**：EOS、长度上限由核心调度器判定；文本停止字符串必须经入口增量解码后触发，并借 `reqs_to_abort` 异步反馈给核心早停。

## 5. 入口架构的三个核心性能取舍

1. **为什么 Tokenize 与 Detokenize 必须留在入口并与核心解耦**：长上下文 BPE 分词、UTF-8 增量解码和停止字符串扫描均为纯 CPU 且受 Python GIL 约束的操作；留在入口后，核心进程只流转紧凑的整型 token ID，彻底消除对 GPU 调度节拍的干扰。
2. **为什么离线批量用惰性生成器逐条渲染提交**：在多进程模式下，第 1 条 prompt 刚分词提交，后台核心即可启动 GPU Prefill，使剩余 N-1 条 prompt 的 CPU 渲染与 GPU 计算并行重叠，避免整批预处理造成的冷启动空窗。
3. **为什么 `FINAL_ONLY` 仍需每轮消费增量并支持入口回传取消**：`FINAL_ONLY` 仅推迟构造用户可见的 `RequestOutput` 以节省对象开销；但跨 token 的停止字符串只能在入口解码后发现，一旦命中必须立即清理入口状态并通过 `reqs_to_abort` 通知核心早停，避免白跑无效 Decode。

## 6. 阅读路线

按顺序追踪完整生命周期：[01 初始化](Core-Modules/01-LLM-and-Initialization.md) → [02 离线编排](Core-Modules/02-Offline-Inference-Flow.md) → [03 Renderer](Core-Modules/03-Renderer-and-EngineInput.md) → [04 InputProcessor](Core-Modules/04-InputProcessor-and-EngineCoreRequest.md) → [05 LLMEngine](Core-Modules/05-LLMEngine-and-Core-Boundary.md) → [06 输出与解码](Core-Modules/06-OutputProcessor-and-Detokenization.md)，随后进入 [02 · Engine Core](../02-Engine-Core/README.md)。

[返回章节目录](README.md) · [开始阅读 Core 01](Core-Modules/01-LLM-and-Initialization.md)
