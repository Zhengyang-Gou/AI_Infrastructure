---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 01-Inference-Entry
done: false
---

# 01 · LLM 初始化与离线推理编排

## 1. 核心问题与设计动机

离线推理入口面对两层生命周期差异：模型权重加载、显存探测、Tokenizer 读取与模板编译是秒级/分钟级的重操作，必须“一次初始化、跨调用长期复用”；而单次 `generate()` 可能涌入数百至数千条长短不一的 prompts，同时面临四个工程痛点——单条/批量参数形态混杂、整批分词完再提交会让 GPU 长时间空等、提交中途报错易泄漏已入队请求、以及 Continuous Batching 必然打乱完成顺序。

`LLM` 通过“**组合 `LLMEngine` + 继承 `OfflineInferenceMixin`**”统一承接这两层职责：初始化时复用引擎内部组件并缓存默认配置，调用时用“浅广播对齐 + 惰性生成器逐条渲染提交 + 内部 ID 全量回滚 + 外部整型 ID 排序恢复”完成离线编排。本篇以用户构造参数与批量 prompts 为输入，止于调用 `LLMEngine` 的 `add_request`/`step`/`abort_request` 并返回有序结果；分词、校验与解码分属第 02、03、05 篇，核心初始化归第 02 章。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [llm.py](../../../../repos/vllm/vllm/entrypoints/llm.py) | `LLM.__init__`、`get_default_sampling_params`、`generate`/`chat`/`enqueue`/`wait_for_completion` | 离线门面、组件引用共享、默认参数字典缓存与接口委托 |
| [llm_engine.py](../../../../repos/vllm/vllm/v1/engine/llm_engine.py) | `LLMEngine.from_engine_args` | 将 `EngineArgs` 转为 `VllmConfig`、选定 Executor 并控制多进程开关 |
| [offline_utils.py](../../../../repos/vllm/vllm/entrypoints/offline_utils.py) | `OfflineInferenceMixin` | `_run_completion`、`_add_completion_requests`、`_render_and_add_requests`、`_add_request`、`_run_engine` |
| [preprocess.py](../../../../repos/vllm/vllm/renderers/inputs/preprocess.py) | `prompt_to_seq` | 将单条字符串/字典/Token 列表统一包装为请求序列 |

| 关键属性 / 状态 | 生命周期与作用 |
| --- | --- |
| `self.llm_engine` / `self.renderer` / `self.input_processor` | 长生命周期引擎与直接共享的内部组件引用，避免词表与预处理器重复加载 |
| `self.default_sampling_params` | 惰性缓存的模型默认生成配置**差异字典**（非可变 `SamplingParams` 实例） |
| `self.request_counter` | 跨调用递增计数器，分配 `"0"`、`"1"` 外部数字字符串 ID，支撑最终排序 |
| `added_request_ids` | 单次提交期局部变量，保存已成功的**内部 ID**，用于中途异常全量回滚 |
| `RequestOutputKind.FINAL_ONLY` | 离线提交前写入采样参数，推迟用户侧 `RequestOutput` 对象构造 |

## 3. 主干机制与关键代码

### 3.1 一次构建长生命周期引擎，共享内部组件并惰性缓存默认参数

`LLM.__init__` 将构造参数归一化为 `EngineArgs` 后，交由 `LLMEngine.from_engine_args()` 生成全局 `VllmConfig`、挑选 `Executor` 类并按 `VLLM_ENABLE_V1_MULTIPROCESSING` 决定是否启用独立核心进程；随后直接复用 `llm_engine.renderer` 与 `input_processor`，并立即调用 `renderer.warmup()` 预热聊天模板（L356）。

```python
# 文件：vllm/entrypoints/llm.py
# 类：LLM
# 函数：__init__
# 源码范围：L339–L356（连续节选）
self.llm_engine = LLMEngine.from_engine_args(
    engine_args=engine_args, usage_context=UsageContext.LLM_CLASS
)
self.model_config = self.llm_engine.model_config
self.engine_class = type(self.llm_engine)

self.request_counter = Counter()
self.default_sampling_params: dict[str, Any] | None = None

supported_tasks = self.llm_engine.get_supported_tasks()
self.supported_tasks = supported_tasks

self.runner_type = self.model_config.runner_type
self.renderer = self.llm_engine.renderer
self.chat_template = load_chat_template(chat_template)
self.input_processor = self.llm_engine.input_processor

self.renderer.warmup(ChatParams(chat_template=self.chat_template))
```

```python
# 文件：vllm/v1/engine/llm_engine.py
# 类：LLMEngine
# 函数：from_engine_args
# 源码范围：L170–L177（连续节选）
# Create the engine configs.
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)

if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
    logger.debug("Enabling multiprocessing for LLMEngine.")
    enable_multiprocessing = True
```

未传 `sampling_params` 时，`get_default_sampling_params()`（L407–L412）仅缓存配置差异字典，每次调用都据此 `SamplingParams.from_optional(**self.default_sampling_params)` 构造新实例，防止离线就地改写污染后续调用。`LLM` 对外四个核心接口均只做轻量校验后委托给 `OfflineInferenceMixin`：

| 公共接口 | 委托目标 | 语义区别 |
| --- | --- | --- |
| `generate` | `_run_completion` | 校验 `runner_type == "generate"`，补默认参数，提交并阻塞收集 |
| `chat` | `_run_chat` | 经聊天模板渲染消息，提交并阻塞收集（实际不经由 `generate`） |
| `enqueue` | `_add_completion_requests` | 仅提交 prompts 并返回内部请求 ID，将提交与等待解耦 |
| `wait_for_completion` | `_run_engine` | 收集引擎当前**所有**未完成请求的结果 |

### 3.2 浅广播对齐参数，借惰性生成器让渲染与提交逐条交替

`_run_completion()` 先调 `_add_completion_requests()`、再调 `_run_engine()`。对齐阶段用 `prompt_to_seq` 与 `_params_to_seq` 将单条输入或单份参数归一化为等长序列（广播直接 `[params] * num_requests` 复制引用，零深拷贝，克隆留给第 03 篇 `InputProcessor`）。紧接着构造**生成器表达式** `(self._preprocess_cmpl_one(p, ...) for p in seq_prompts)` 传入 `_render_and_add_requests()`，使消费循环每渲染完一条就立刻调用 `_add_request()` 投入引擎，无需等待整批分词结束。

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_add_request
# 源码范围：L559–L571（连续节选）
if isinstance(params, SamplingParams):
    # We only care about the final output
    params.output_kind = RequestOutputKind.FINAL_ONLY

request_id = str(next(self.request_counter))

return self.llm_engine.add_request(
    request_id,
    prompt,
    params,
    lora_request=lora_request,
    priority=priority,
)
```

### 3.3 内部 ID 保障异常全量回滚，外部整型 ID 支撑结果保序

`_render_and_add_requests()` 遍历生成器并记录每次 `add_request()` 返回的**内部请求 ID**；一旦第 $k$ 条在渲染或校验中抛异常，`except` 分支立即以 `internal=True` 批量撤销前 $k-1$ 条已入队请求，防止僵尸请求滞留核心占用显存与算力。进入 `_run_engine()` 后，持续调用 `LLMEngine.step()` 直到 `has_unfinished_requests()` 为假，仅收集 `output.finished` 项；由于输出处理已将 `output.request_id` 还原为外部数字字符串，最终用 `sorted(outputs, key=lambda x: int(x.request_id))`（L626）恢复原始输入顺序。

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_render_and_add_requests
# 源码范围：L544–L550（连续节选）
        added_request_ids.append(request_id)
except Exception as e:
    if added_request_ids:
        self.llm_engine.abort_request(added_request_ids, internal=True)
    raise e

return added_request_ids
```

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_run_engine
# 源码范围：L594–L599（连续节选）
while self.llm_engine.has_unfinished_requests():
    step_outputs = self.llm_engine.step()
    for output in step_outputs:
        assert isinstance(output, output_type)
        if output.finished:
            outputs.append(output)  # type: ignore[arg-type]
```

## 4. 容易误解的点

- **`renderer.warmup()` 与 GPU 预热不同，单卡也不等于同进程**：前者只预热 Jinja2 聊天模板，CUDA 预热在 `EngineCore` 初始化中；只要 `VLLM_ENABLE_V1_MULTIPROCESSING` 为真（V1 默认开启），单卡下入口与核心依然是独立进程。
- **`_add_request` 会就地改写调用方的 `SamplingParams`**：广播复用了同一引用且未先克隆，写入 `FINAL_ONLY` 会改动用户手里对象；因此 `LLM` 默认参数也必须缓存配置字典而非共享实例。
- **`LLMEngine.step()` 返回空列表不代表结束**：`FINAL_ONLY` 下只要本轮无请求恰好完成就返回 `[]`，退出循环必须依赖 `has_unfinished_requests()`；离线批量提交也不代表 GPU 一次性全批算完，每轮合批完全由核心调度器按预算决定。
- **回滚用内部 ID，排序用外部 ID**：`added_request_ids` 存的是带随机后缀的内部 ID，回滚必须传 `internal=True`；最终 `RequestOutput.request_id` 已恢复为 `"0"`、`"1"` 外部 ID，可直接 `int()` 排序。
- **离线入口忽略 `renderer_num_workers > 1`，且 `wait_for_completion()` 不可按 ID 过滤**：同步 `LLM` 走串行渲染路径（L362–L371 显式警告），而多次 `enqueue()` 后调用 `wait_for_completion()` 会一并收集引擎内全部未完成请求。

## 5. 性能视角与自测

- **零副本共享与字典缓存压低前端常驻开销**：复用 `llm_engine.renderer`/`input_processor` 避免了百 MB 级词表与多模态预处理器重复加载；缓存差异字典既省去重复解析 `generation_config`，又彻底隔绝跨批次参数污染。
- **惰性生成器 + `FINAL_ONLY` 同时打通“早喂料”与“低 GC”**：默认多进程下，第 1 条 prompt 渲染提交后后台 `EngineCoreProc` 立刻启动 GPU Prefill，与剩余 $N-1$ 条的 CPU 分词并行重叠；同时 `FINAL_ONLY` 避免每步构造海量短命 `RequestOutput`，大幅降低入口 Python GC 压力。
- **超长文本/重多模态批量的单线程喂料限制**：离线 `LLM` 不消费渲染线程池，同步提交循环跑完前不会进入 `_run_engine()`；若单线程渲染速率慢于 GPU 消费速率，应改用 `AsyncLLM` 或前置异步预处理。

**自测思考：**
1. 如果把 `default_sampling_params` 直接缓存为一个可复用的 `SamplingParams` 实例，连续调用离线 `generate` 与自定义流式任务会引发什么 bug？
2. 如果把 `_add_completion_requests` 里的生成器表达式改成列表推导式，在多进程离线推理 10,000 条长 Prompt 时会对 GPU 利用率曲线造成什么影响？
3. 为什么 `_render_and_add_requests` 异常回滚必须传 `internal=True`，而 `_run_engine` 结尾却可以直接对 `output.request_id` 做 `int()` 排序？

> [!note]- 参考答案
>
> 1. **共享可变对象污染**：`_add_request()` 会就地把 `params.output_kind` 改成 `RequestOutputKind.FINAL_ONLY`。若直接缓存同一个 `SamplingParams` 实例，后续流式或复用默认参数的任务会被悄悄锁死成 `FINAL_ONLY`，丢失中间流式输出或夹带前次残留修改。
>
> 2. **出现明显的前期 GPU 零利用率空窗**：列表推导式会强制先在 CPU 上串行 tokenize 完 10,000 条长 Prompt，期间核心进程收不到任何请求、GPU 长时间闲置在 0%；生成器表达式让第 1 条渲染完立刻入队，后台核心马上开始 GPU Prefill，与剩余 9,999 条的 CPU 渲染重叠。
>
> 3. **内外 ID 所处边界不同**：`LLMEngine.add_request()` 返回并存入 `added_request_ids` 的是带 8 位随机后缀的**内部 ID**，回滚必须传 `internal=True` 跳过外部 ID 映射；而最终 `RequestOutput.request_id` 在输出阶段已还原为离线计数器分配的外部数字字符串（`"0"`, `"1"`, ...），可直接 `int()` 排序。

[章节目录](../README.md) · [整体框架](../Overview.md) · [下一篇：Renderer 与输入表示](02-Renderer-and-EngineInput.md)
