---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 02-Engine-Core
done: false
---

# 01 · EngineCore 与初始化

## 1. 核心问题与设计动机

LLM 推理启动面临一个硬依赖：调度器必须在启动时知道确切的 KV Cache 块容量与块大小，而可用 KV 显存只有等模型权重落卡、并实测出前向激活峰值后才能确定。同时，模型编译、CUDA Graph 预热和常驻对象分配开销巨大，必须一次做完并与运行期热路径彻底隔离。

本篇以 `VllmConfig` 和 `executor_class` 为输入，止于就绪的 `EngineCore` 实例与各组件依赖装配；容量计算公式、显存探测细节与多批在途实现分属 04、05、09。

## 2. 核心数据结构与源码入口

| 文件 | 核心类 / 方法 | 职责 |
| --- | --- | --- |
| [core.py](../../../../repos/vllm/vllm/v1/engine/core.py) | `EngineCore.__init__`、`_initialize_kv_caches` | 编排组件创建顺序、缓存初始化与热路径绑定 |
| [abstract.py](../../../../repos/vllm/vllm/v1/executor/abstract.py) | `Executor` | 抽象执行器构造、显存探测、KV 初始化与模型预热接口 |

| 核心属性 | 职责 |
| --- | --- |
| `model_executor` | 持有并驱动底层 Worker，负责模型加载、缓存绑定与前向执行 |
| `kv_cache_config` | 缓存分组与物理块数蓝图，由探测结果生成并注入调度器 |
| `scheduler` | 管理所有请求生命周期、调度配额与结果写回（类由配置动态解析） |
| `structured_output_manager` | 维护结构化输出的语法后端与异步编译任务 |
| `batch_queue` | 多批在途缓冲队列（`max_concurrent_batches > 1` 时启用） |
| `step_fn` | 启动时静态绑定的单步执行方法引用（`step` 或 `step_with_batch_queue`） |
| `request_block_hasher` | 开启前缀缓存或 KV connector 时预构建的块哈希函数 |
| `aborts_queue` | 跨线程取消快速通道，承接模型执行期间到达的取消 ID |

## 3. 主干机制与关键代码

### 3.1 必须先完成显存探测与执行侧缓存初始化，才能实例化 Scheduler

`EngineCore.__init__` 先构造 `model_executor` 加载模型，随后调用 `_initialize_kv_caches()` 依次执行：收集各层 `KVCacheSpec` → 探测可用显存 → 生成各 Worker 与调度侧的 `KVCacheConfig`（若触发 auto-fit 缩短 `max_model_len`，同步回传所有 Worker）→ 让执行器分配物理 KV 张量并编译/预热模型。拿到确切块数与 `block_size` 后，才动态解析调度器类并实例化 `self.scheduler`。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：_initialize_kv_caches
# 源码范围：L328–L332（连续节选）
vllm_config.validate_block_size()

self.model_executor.initialize_from_config(kv_cache_configs)
if not envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
    self.model_executor.compile_or_warm_up_model()
```

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：__init__
# 源码范围：L160–L168（连续节选）
self.scheduler: SchedulerInterface = Scheduler(
    vllm_config=vllm_config,
    kv_cache_config=kv_cache_config,
    structured_output_manager=self.structured_output_manager,
    include_finished_set=include_finished_set,
    log_stats=self.log_stats,
    block_size=scheduler_block_size,
    hash_block_size=hash_block_size,
)
```

### 3.2 用方法引用静态绑定执行策略，并在启动末尾冻结 Python 堆对象

根据 `vllm_config.max_concurrent_batches` 决定是否创建 `batch_queue` 后，初始化阶段一次性把 `self.step_fn` 指向 `self.step` 或 `self.step_with_batch_queue`，让外层驱动循环零分支调用。紧接着创建 `aborts_queue`，并在构造收尾调用 `freeze_gc_heap()` 与 `enable_envs_cache()`，把启动期产生的数万个常驻对象移出 Python 垃圾回收扫描范围，同时缓存环境变量读取结果。

```python
# 文件：vllm/v1/engine/core.py
# 类：EngineCore
# 函数：__init__
# 源码范围：L231–L242（连续节选）
self.step_fn = (
    self.step if self.batch_queue is None else self.step_with_batch_queue
)
self.async_scheduling = vllm_config.scheduler_config.async_scheduling

self.aborts_queue = queue.Queue[list[str]]()

self._idle_state_callbacks: list[Callable] = []

# Mark the startup heap as static so that it's ignored by GC.
# Reduces pause times of oldest generation collections.
freeze_gc_heap()
```

## 4. 容易误解的点

- **`KVCacheConfig` 不是物理显存本身**：它只是布局与容量描述；物理 KV 张量在 `initialize_from_config` 里由执行侧分配，调度侧据此初始化逻辑块池。
- **初始化期间核心会主动修正不兼容的调度策略**：遇到无 KV Cache 的编码器模型或含 `non_causal` 注意力层时，核心会在建调度器前强制关闭 `enable_chunked_prefill` 与 `enable_prefix_caching`，防止破坏注意力语义。
- **`step_fn` 绑定与是否跨进程正交**：`step` vs `step_with_batch_queue` 取决于是否允许多个批次在途，而同进程/多进程取决于客户端通信模式，二者互不绑定。
- **`freeze_gc_heap()` 必须与 `shutdown()` 配对解冻**：常驻对象被冻结后不参与 GC，因此进程内销毁引擎（如单测）时 `shutdown()` 必须显式调用 `gc.unfreeze()`，否则权重与缓存引用无法回收会导致显存泄漏。

## 5. 性能视角与自测

- **为什么“先探测显存、后建 Scheduler”决定显存利用率上限**：推理激活峰值取决于模型结构、`max_num_batched_tokens` 与编译图开销，无法仅靠静态公式精确估算。先实测剩余显存并一次切分出固定块池，能让调度器在零 OOM 风险下吃满显存，避免运行期动态扩缩容引发显存碎片和分配器停顿。
- **为什么编译预热、GC 冻结与环境变量缓存在启动收尾一起做**：`compile_or_warm_up_model()` 消除首请求冷启动（JIT 编译、CUDA Graph 捕获、内存池热身）；`freeze_gc_heap()` 避免运行中 Python 老年代 GC 周期性扫描大量权重元数据造成数十毫秒 STW 尾延迟抖动；`enable_envs_cache()` 消除热路径里频繁读 `os.environ` 的开销。
- **为 09 异步调度与多批流水埋下的演进伏笔**：`batch_queue`、`step_fn` 与 `async_scheduling` 都在启动时静态落位，确保高并发/流水线并行场景下能够无缝切换执行策略而不引入额外分支损耗。

**自测思考：**
1. 如果把 `Scheduler` 的构造提前到 `_initialize_kv_caches()` 之前，会在哪些配置字段和运行时约束上出现不可解的矛盾？
2. 为什么在线推理中 Python 的老年代 GC 会直接表现为 TPOT 毛刺，而 `freeze_gc_heap()` 能缓解它？
3. `compile_or_warm_up_model()` 为什么必须放在 `initialize_from_config()`（KV 张量就绪）之后？

> [!note]- 参考答案
>
> 1. **块容量、最大长度与特性开关都未敲定**：`_initialize_kv_caches()` 之后才能得到实测算出的 `num_gpu_blocks` 和 `KVCacheConfig`（块池无法提前初始化）；若触发 auto-fit，还会收缩 `max_model_len`；此外，对无 KV Cache 或含 `non_causal` 注意力层的模型，核心也在探测规格后主动关闭 `enable_chunked_prefill` 与 `enable_prefix_caching`。提前构造 `Scheduler` 会全部拿到无效或过期约束。
>
> 2. **GC 扫描常驻对象造成主循环 STW 停顿**：Python 的 Generation 2（老年代）GC 会遍历全部存活容器对象；引擎启动期会创建数万个长期存活的配置、模型元数据与词表对象，周期性扫描会阻塞核心进程主线程数毫秒至数十毫秒，直接拉长当前 Decode 步的 TPOT。`freeze_gc_heap()` 将启动堆移出 GC 追踪集合，使运行期 GC 只扫描短命请求对象，大幅压低停顿时长。
>
> 3. **预热与图捕获依赖已绑定的物理 KV 地址**：`compile_or_warm_up_model()` 中的算子预热、`_dummy_run()` 和 CUDA Graph 捕获都要实际运行 Attention 路径并固定 KV 张量的显存地址；若物理 KV 尚未通过 `initialize_from_config()` 分配并绑定，前向与图捕获均无法执行。

[章节目录](../README.md) · [整体框架](../Overview.md) · [下一篇：Request 与请求接收](02-Request-and-Admission.md)
