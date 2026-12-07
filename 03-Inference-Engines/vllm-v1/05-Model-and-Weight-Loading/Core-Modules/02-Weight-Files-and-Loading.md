---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# 02 · 权重文件与加载流程

## 1. 核心问题与设计动机

大模型权重动辄几十到数百 GB，来源格式多样（`safetensors`、PyTorch `.bin`、分片索引、甚至同目录混放 consolidated 与 sharded 两套权重）。如果把整份 Checkpoint 一次性反序列化到 CPU 内存再拷贝到 GPU，不仅极易触发宿主机 OOM，还会让冷启动耗时飙升到数分钟。

vLLM 将“怎么读文件”与“怎么填参数”解耦：`BaseModelLoader` 固化加载模板，`DefaultModelLoader` 按格式过滤分片文件并以 `(name, tensor)` 生成器流式吐出张量，交由模型自身消费。本篇止于调用 `model.load_weights(...)`；融合路由与参数拷贝归 03。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [gpu_model_runner.py](../../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `GPUModelRunner.load_model` | 按 `load_config` 取加载器并记录加载显存与耗时 |
| [base_loader.py](../../../../repos/vllm/vllm/model_executor/model_loader/base_loader.py) | `BaseModelLoader.load_model` | 编排“上下文构造 → `load_weights` → 后处理 → `eval()`”模板 |
| [default_loader.py](../../../../repos/vllm/vllm/model_executor/model_loader/default_loader.py) | `DefaultModelLoader._prepare_weights`、`load_weights` | 发现本地分片、过滤冗余文件、驱动流式装载与缺失检查 |
| [weight_utils.py](../../../../repos/vllm/vllm/model_executor/model_loader/weight_utils.py) | `safetensors_weights_iterator` | 通过 `safe_open` 按需逐张量产出 `(name, tensor)` |

## 3. 主干机制与关键代码

### 3.1 Runner 通过注册表解耦加载策略，并包裹显存与耗时统计

`GPUModelRunner.load_model()` 不直接碰文件系统，而是根据 `load_config` 从注册表获取对应 loader（`auto`/`hf`/`safetensors` 均路由至 `DefaultModelLoader`），并用 `DeviceMemoryProfiler` 记录模型权重占用的显存增量：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：load_model
# 源码范围：L5319–L5326（连续节选）
with DeviceMemoryProfiler() as m:
    time_before_load = time.perf_counter()
    if load_dummy_weights:
        self.load_config.load_format = "dummy"
    model_loader = get_model_loader(self.load_config)
    self.model = model_loader.load_model(
        vllm_config=self.vllm_config, model_config=self.model_config
    )
```

`BaseModelLoader.load_model()` 随后在目标 `dtype/device` 上下文中依次执行 `initialize_model()`、子类 `load_weights()`、共用后处理 `process_weights_after_loading()`，最后返回 `model.eval()`。

### 3.2 `_prepare_weights` 按格式匹配并用分片索引过滤重复文件

本地 `safetensors` 路径先锁定 `*.safetensors` 模式，若目录中存在 `model.safetensors.index.json`，只保留索引登记的分片文件，避免把目录里并存的 consolidated 与 sharded 权重重复读两遍：

```python
# 文件：vllm/model_executor/model_loader/default_loader.py
# 类：DefaultModelLoader
# 函数：_prepare_weights
# 源码范围：L168–L174（连续节选）
elif (
    load_format == "safetensors"
    or load_format == "fastsafetensors"
    or load_format == "instanttensor"
):
    use_safetensors = True
    allow_patterns = ["*.safetensors"]
```

### 3.3 `safetensors` 流式逐张量产出，再由 `model.load_weights` 消费并校验完整性

默认的 `safetensors_weights_iterator()` 借 `safe_open` 按 key 逐个产出张量（支持在 MoE 等场景跳过不属于本卡的专家权重），再经 `get_all_weights()` 喂给 `model.load_weights()`：

```python
# 文件：vllm/model_executor/model_loader/weight_utils.py
# 类：无（模块级函数）
# 函数：safetensors_weights_iterator
# 源码范围：L967–L972（连续节选）
with safe_open(st_file, framework="pt") as f:
    for name in f.keys():  # noqa: SIM118
        if should_skip_weight(name, local_expert_ids):
            continue
        param = f.get_tensor(name)
        yield name, param
```

```python
# 文件：vllm/model_executor/model_loader/default_loader.py
# 类：DefaultModelLoader
# 函数：load_weights
# 源码范围：L427–L433（连续节选）
loaded_weights = model.load_weights(self.get_all_weights(model_config, model))

self.counter_after_loading_weights = time.perf_counter()
logger.info_once(
    "Loading weights took %.2f seconds",
    self.counter_after_loading_weights - self.counter_before_loading_weights,
)
```

装载完成后，`DefaultModelLoader` 对可跟踪的非量化模型默认检查是否有缺失未装载参数，防止静默带着随机未初始化权重上线。

## 4. 容易误解的点

- **迭代产出的 `(name, tensor)` 不是模型里的 `nn.Parameter`**：它只是从磁盘读取出的源张量，需要经 `model.load_weights()` 映射、切片并 `copy_` 到目标 GPU 参数中，随后即可释放。
- **`load_format="auto"` 不等价于“直接读第一个 safetensors”**：`auto` 在本地源码中还会额外探测 Mistral 等特殊格式分支；排查格式差异时应显式指定 `load_format="safetensors"`。
- **逐项迭代 ≠ 内存峰值恒等于单个张量**：底层实际走 `mmap`、eager 预读还是多线程预取取决于 `safetensors_load_strategy`，不同策略在启动速度与宿主机页缓存占用之间权衡不同。
- **跳过权重必须由规则显式声明**：未知权重名或缺失参数不会一律静默忽略，`should_skip_weight` 仅跳过明确无关的专家或规则允许项。

## 5. 性能视角与自测

- **流式迭代器 + `safetensors` 零反序列化开销大幅压低冷启动内存与耗时**：传统 `torch.load`（pickle）需要先把整个分片读入并反序列化进 CPU 堆内存，容易撑爆容器内存限额；`safetensors` 基于 mmap 直接按偏移定位单个张量字节，逐个拷进 GPU 后即丢弃引用，极大降低宿主机 RAM 峰值。
- **源端提前过滤（`should_skip_weight`）避免无效磁盘 I/O**：在大规模 MoE + EP 部署中，每个 rank 只持有部分专家，迭代器在 `get_tensor()` 之前直接跳过非本地专家，省下成倍的磁盘读带宽与 PCIe 搬运。
- **可插拔 loader 面向 70B+ 超大模型冷启动优化**：把文件读取抽象为 `get_model_loader()`，让生产环境可无缝切到 `fastsafetensors`（GDS / 异步多线程预取）或 `runai_streamer`，无需改动任何模型代码即可把数分钟冷启动压到十几秒。

**自测思考：**
1. 如果一个本地模型目录里同时放了 `model.safetensors` 和 `model-00001-of-00002.safetensors` + `index.json`，vLLM 靠什么避免把权重重复加载两遍？
2. 为什么 `safetensors_weights_iterator` 要在 `f.get_tensor(name)` 之前调用 `should_skip_weight()`？
3. 在评估大模型服务弹性扩容（Autoscaling）速度时，为什么权重加载器（`safetensors` vs `fastsafetensors`）往往是冷启动第一瓶颈？

> [!note]- 参考答案
>
> 1. **优先读取分片索引文件过滤文件列表**：`_prepare_weights()` 发现目录中存在 `model.safetensors.index.json` 时，只保留索引文件 `weight_map` 中明确登记的分片文件路径，自动忽略同目录下冗余的 consolidated 单文件（或其他未索引文件），避免同一参数被重复读取两遍。
>
> 2. **在真正触发磁盘 I/O 与内存映射拷贝前跳过无关张量**：`f.keys()` 只读取 safetensors 极小的 JSON 头部元数据，几乎零开销；而 `f.get_tensor(name)` 会实际访问磁盘页并创建 Tensor。在大规模 MoE + EP 部署中，提前调用 `should_skip_weight()` 过滤掉非本地专家权重，可直接省掉成倍的磁盘读带宽与 PCIe 搬运。
>
> 3. **超大权重体积叠加单线程/页缓存瓶颈主导冷启动时长**：一个 70B FP16 模型约 140 GB、DeepSeek-R1 级 MoE 更达数百 GB；默认顺序加载受单线程读盘、操作系统页缓存抖动与 H2D 拷贝串行化限制，耗常常达数十秒至数分钟（远超模型构造与显存探测）。改用 `fastsafetensors`（多线程异步预取 / GPUDirect Storage）或流式加载器可直接把 I/O 吞吐打满硬件上限，大幅缩短弹性扩容就绪时间。

[章节目录](../README.md) · [上一篇：Worker 与模型构造](01-Worker-and-Model-Construction.md) · [下一篇：权重映射与后处理](03-Weight-Mapping-and-Postprocessing.md)
