# 01 · LLM 与初始化

## 1. 核心问题与设计动机

模型权重加载、显存探测、Tokenizer 读取与聊天模板编译是秒级甚至分钟级的重操作，而单次 `generate()` 调用是毫秒级的短任务。离线入口 `LLM` 的核心设计目标是把“一次初始化、长期复用”的引擎生命周期与每次请求状态彻底分离，同时用一个极简门面适配多进程/同进程模式、不同 Executor 与多种推理任务。

本篇以用户传入的配置参数与公共调用为输入，止于取得就绪的 `LLMEngine` 并委托给 `OfflineInferenceMixin`；批量编排、组件装配与核心初始化分属第 02、05 篇及第 02 章。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [llm.py](../../../vllm/vllm/entrypoints/llm.py) | `LLM.__init__`、`get_default_sampling_params`、`generate`/`chat`/`enqueue`/`wait_for_completion` | 离线门面、配置归集、默认参数与 Mixin 委托 |
| [llm_engine.py](../../../vllm/vllm/v1/engine/llm_engine.py) | `LLMEngine.from_engine_args` | 将 `EngineArgs` 转为 `VllmConfig`、选定 Executor 并控制多进程开关 |

| 核心属性 | 生命周期与作用 |
| --- | --- |
| `EngineArgs` / `VllmConfig` | 前者承接用户构造参数，后者是工厂产出的全局唯一运行配置 |
| `self.llm_engine` | 跨多次 `generate()` 复用的引擎实例 |
| `self.renderer`、`self.input_processor` | 直接共享 `llm_engine` 内部创建的组件引用，保持配置与词表唯一 |
| `self.request_counter` | 跨调用递增计数器，为离线请求分配外部数字字符串 ID |
| `self.default_sampling_params` | 惰性缓存的模型默认生成配置差异字典（非 `SamplingParams` 实例） |

## 3. 主干机制与关键代码

### 3.1 初始化一次建立长生命周期引擎，直接共享引擎内部组件引用

`LLM.__init__` 将用户参数归一化为 `EngineArgs` 后，调用 `LLMEngine.from_engine_args()` 完成引擎构建，随后复用引擎持有的 `renderer` 与 `input_processor`（避免重复加载词表与处理器），并立即调用 `renderer.warmup()` 预热聊天模板（L356）。

```python
# 文件：vllm/entrypoints/llm.py
# 类：LLM
# 函数：__init__
# 源码范围：L339–L352（连续节选）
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
```

### 3.2 两个同名 from_engine_args 分属入口拆包与引擎配置工厂

`LLM.from_engine_args` 只是把 `EngineArgs` 拆包回传给 `LLM.__init__`；真正负责构建 `VllmConfig`、依据并行配置挑选 `Executor` 类、并结合环境变量 `VLLM_ENABLE_V1_MULTIPROCESSING` 决定是否启用独立核心进程的是 `LLMEngine.from_engine_args`。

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

### 3.3 默认参数惰性缓存不可变字典，公共入口统一委托 Mixin 编排

未传 `sampling_params` 时，`get_default_sampling_params()` 首次从 `model_config` 读取差异字典并缓存，后续每次生成都据该字典创建全新的 `SamplingParams`，防止某次调用就地修改污染后续请求。

```python
# 文件：vllm/entrypoints/llm.py
# 类：LLM
# 函数：get_default_sampling_params
# 源码范围：L407–L412（连续节选）
def get_default_sampling_params(self) -> SamplingParams:
    if self.default_sampling_params is None:
        self.default_sampling_params = self.model_config.get_diff_sampling_param()
    if self.default_sampling_params:
        return SamplingParams.from_optional(**self.default_sampling_params)
    return SamplingParams()
```

`LLM` 采用“继承 `OfflineInferenceMixin` + 组合 `LLMEngine`”的混合模式，对外四个核心方法均只做轻量校验后直接委托：

| 公共接口 | 委托目标 | 语义区别 |
| --- | --- | --- |
| `generate` | `_run_completion` | 校验 `runner_type == "generate"`，补默认参数，提交并阻塞收集 |
| `chat` | `_run_chat` | 经聊天模板渲染消息，提交并阻塞收集 |
| `enqueue` | `_add_completion_requests` | 仅提交 prompts 并返回请求 ID，将提交与等待解耦 |
| `wait_for_completion` | `_run_engine` | 收集引擎当前**所有**未完成请求的结果 |

## 4. 容易误解的点

- **`renderer.warmup()` 与 GPU 模型预热完全不同**：前者仅预热入口侧的聊天模板/渲染逻辑；模型编译与 CUDA Graph 捕获发生在 `EngineCore` 初始化中。
- **单卡部署不等于入口与核心同进程**：只要 `VLLM_ENABLE_V1_MULTIPROCESSING` 为真（V1 默认开启），单卡下 `LLMEngine` 与 `EngineCore` 依然分属独立进程。
- **`LLM.chat` 实际直接调用 `_run_chat`**：尽管其 docstring 仍保留“调用 `generate`”的旧描述，实际代码直接走聊天专用编排分支。
- **`wait_for_completion()` 无法按请求 ID 过滤**：连续多次 `enqueue` 后，一次 `wait_for_completion()` 会一并等待并收集引擎内所有未完成请求；且多进程下 `enqueue` 发出后后台核心即已开始计算。
- **离线入口忽略 `renderer_num_workers > 1`**：同步 `LLM` 走串行渲染路径，渲染线程池仅在异步 `AsyncLLM` / `vllm serve` 中生效（L362–L371 会显式警告）。

## 5. 性能视角与自测

- **共享组件引用避免百 MB 级词表与预处理器重复加载**：大型模型（尤其是多模态模型）的 Tokenizer 与图像预处理器占用可观内存与初始化时间，`LLM` 直接引用 `llm_engine.renderer` 与 `input_processor`，实现零副本复用；配合 `renderer.warmup()` 消除首个请求上的 Jinja2 模板冷编译延迟。
- **缓存配置字典而非缓存 `SamplingParams` 实例**：离线流程会就地改写参数（如强制设为 `FINAL_ONLY`），缓存差异字典既省去了重复读取 `generation_config` 的开销，又以极微小的对象创建成本彻底隔绝了跨批次状态污染。
- **离线大规模多模态批处理的潜在前端瓶颈**：因为离线 `LLM` 不消费 `renderer_num_workers` 线程池，当单批包含大量高分辨率图片/视频时，同步单线程预处理会拖慢 GPU 喂料，此时应优先切换至 `AsyncLLM` 或前置异步预处理。

**自测思考：**
1. 如果把 `default_sampling_params` 直接缓存为一个可复用的 `SamplingParams` 实例，在连续调用离线 `generate` 与自定义流式任务时会引发什么问题？
2. 为什么 vLLM V1 即使在单 GPU 离线 `LLM` 场景下，依然默认由 `VLLM_ENABLE_V1_MULTIPROCESSING` 开启独立核心进程？
3. 在什么场景下适合把 `generate()` 拆成 `enqueue()` + `wait_for_completion()` 来调用？

<details>
<summary>参考答案</summary>

1. **共享可变对象污染**：离线提交 `_add_request()` 会就地把 `params.output_kind` 改成 `RequestOutputKind.FINAL_ONLY`（且未先克隆）。若直接缓存同一个 `SamplingParams` 实例，后续自定义流式或复用默认参数的任务也会被悄悄锁死成 `FINAL_ONLY`，导致丢失中间流式输出或夹带前次调用的残留修改。
2. **隔离 Python GIL 与前端 CPU 抖动**：离线入口仍需承担 Tokenizer、Detokenizer、停止字符串扫描与结果对象组装等纯 Python 重任务。拆成独立 `EngineCoreProc` 进程后，主进程的逐条渲染/解码可以与后台进程的 GPU 调度与执行并行重叠，避免前端 CPU 拖慢 GPU 喂料节奏。
3. **分批异步投递或异构任务合批**：当需要分多次提交不同参数/不同任务类型（如多组 prompt 各自配不同 `SamplingParams` 或混排生成与池化请求），希望先全部塞入引擎队列再统一利用 Continuous Batching 跑完收齐结果时，拆成多次 `enqueue()` + 一次 `wait_for_completion()` 最合适（注意它收集的是引擎内全部未完成请求）。

</details>

[章节目录](../README.md) · [整体框架](../Overview.md) · [下一篇：离线推理流程编排](02-Offline-Inference-Flow.md)
