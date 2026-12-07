---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# 01 · Worker 与模型构造

## 1. 核心问题与设计动机

Hugging Face 的通用模型类面向训练与研究灵活性，缺少融合线性层、PagedAttention 接口、自定义量化方法与张量并行切分钩子；同时，如果在 CUDA 上下文尚未初始化前拍显存基线，后续预算计算就会漏算驱动与通信框架的底噪显存。

`Worker.init_device()` 先就位设备环境与基线快照并创建 `GPUModelRunner`，再由 `ModelRegistry` 和 `initialize_model()` 在统一配置上下文中实例化 vLLM 专用模型空壳。本篇以 `VllmConfig` 为输入，止于模型实例与参数容器创建完成；权重读取与参数写入归 02、03。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [gpu_worker.py](../../../../repos/vllm/vllm/v1/worker/gpu_worker.py) | `Worker.init_device` | 绑定 CUDA 设备、拍摄初始显存快照并构造 `GPUModelRunner` |
| [model_loader/utils.py](../../../../repos/vllm/vllm/model_executor/model_loader/utils.py) | `_get_model_architecture`、`initialize_model` | 解析架构类、注入量化配置并在统一上下文中实例化模型 |
| [models/registry.py](../../../../repos/vllm/vllm/model_executor/models/registry.py) | `_ModelRegistry.resolve_model_cls` | 按架构名与 `model_impl` 路由到对应 vLLM 模型类 |

| 关键对象 | 层次与作用 |
| --- | --- |
| `model_config.hf_config` | 模型结构元数据（层数、头数、架构名），不含权重数值 |
| `model_class` | 注册表解析得到的 vLLM `nn.Module` 实现类 |
| `model` | 构造得到的空参数容器实例，等待加载器填充权重 |
| `self.model_runner` | Worker 持有的执行与资源管理载体（主线为 V1 `GPUModelRunner`） |

## 3. 主干机制与关键代码

### 3.1 先就位 CUDA 环境再拍初始快照，确保总显存预算口径准确

`Worker.init_device()` 完成设备选择、dtype 检查、通信环境初始化、种子设置和缓存清理后，第一时间拍摄 `init_snapshot` 并算出整进程允许使用的 `requested_memory`，随后实例化 V1 `GPUModelRunner`：

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：init_device
# 源码范围：L394–L396（连续节选）
# take current memory snapshot
self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
self.requested_memory = request_memory(init_snapshot, self.cache_config)
```

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：init_device
# 源码范围：L419–L423（连续节选）
from vllm.v1.worker.gpu_model_runner import (
    GPUModelRunner as GPUModelRunnerV1,
)

self.model_runner = GPUModelRunnerV1(self.vllm_config, self.device)
```

### 3.2 注册表按 `architectures` 解析受支持的 vLLM 实现类，并缓存类解析结果

`_get_model_architecture()` 从 `hf_config.architectures` 读取架构列表，交由注册表按 `model_impl` 解析出专用实现类（未原生支持的架构才可能回退 Transformers 后端），外部包装函数按配置键缓存解析得到的类引用：

```python
# 文件：vllm/model_executor/model_loader/utils.py
# 类：无（模块级函数）
# 函数：_get_model_architecture
# 源码范围：L204–L212（连续节选）
def _get_model_architecture(model_config: ModelConfig) -> tuple[type[nn.Module], str]:
    from vllm.model_executor.models.adapters import as_embedding_model, as_seq_cls_model

    architectures = getattr(model_config.hf_config, "architectures", None) or []

    model_cls, arch = model_config.registry.resolve_model_cls(
        architectures,
        model_config=model_config,
    )
```

### 3.3 `initialize_model` 通过 `set_current_vllm_config` 统一注入全局配置上下文

新式模型类只需接收 `(vllm_config, prefix)` 两个参数，并在 `set_current_vllm_config(...)` 上下文中构建所有子层，使底层 Attention、量化方法与编译追踪自动感知当前配置与层路径前缀：

```python
# 文件：vllm/model_executor/model_loader/utils.py
# 类：无（模块级函数）
# 函数：initialize_model
# 源码范围：L49–L64（连续节选）
if model_config is None:
    model_config = vllm_config.model_config
if model_class is None:
    model_class, _ = get_model_architecture(model_config)

if vllm_config.quant_config is not None:
    configure_quant_config(vllm_config.quant_config, model_class)

signatures = inspect.signature(model_class.__init__)
all_params = [param.name for param in signatures.parameters.values()]
if "vllm_config" in all_params and "prefix" in all_params:
    # new-style model class
    with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
        model = model_class(vllm_config=vllm_config, prefix=prefix)
        record_metadata_for_reloading(model)
        return model
```

## 4. 容易误解的点

- **构造 `GPUModelRunner` ≠ 已加载权重**：Runner 创建后模型尚未实例化，权重加载由后续独立的 `load_model()` 触发。
- **架构解析缓存 ≠ 共享模型权重**：`get_model_architecture()` 缓存的是“配置键 → Python 模型类”的映射，避免重复导入模块，绝不会让多个引擎复用同一份权重张量。
- **vLLM 构造模型不是调用 `AutoModelForCausalLM.from_pretrained`**：原生受支持模型会实例化 vLLM 自己重写的类（内置融合层与 PagedAttention 接线），且参数容器创建时默认在目标 `device/dtype` 上下文中直接分配，不先在 CPU 随机初始化再搬移。

## 5. 性能视角与自测

- **直接在目标 `device/dtype` 构造空壳避免冷启动双倍开销**：传统框架常先在 CPU 上以 FP32 初始化参数再 `.to(dtype).cuda()`，对 70B 模型意味着 280 GB CPU 内存峰值与漫长初始化；vLLM 在加载模板设置的目标设备/精度上下文中直接构造参数容器，省去冗余初始化与类型转换。
- **上下文透传 `prefix` 是编译与 Attention 静态绑定的前提**：通过 `set_current_vllm_config(..., prefix=prefix)`，每个 Attention 层在实例化瞬间就能将自己的唯一层名注册到 `static_forward_context`，支撑后续 `bind_kv_cache` 与 `torch.compile` 零动态查找。
- **基线快照时机决定了 KV 显存预算的精准度**：在 CUDA 上下文建立后立即拍 `init_snapshot`，既把驱动底噪排除出误算，又在总显存不足 `requested_memory` 时快速失败。

**自测思考：**
1. 为什么 vLLM 要自己维护一套 `ModelRegistry` 重写主流开源模型，而不是直接复用 Hugging Face `transformers` 的模型类？
2. `get_model_architecture()` 的缓存命中时省掉了什么开销？它能让第二个引擎跳过权重读取吗？
3. 为什么 `initialize_model()` 要在 `set_current_vllm_config(..., prefix=prefix)` 上下文里构造模型？

> [!note]- 参考答案
>
> 1. **推理级算子融合、PagedAttention 接线与并行/量化钩子无法靠通用训练类获得**：HF `transformers` 面向研究与训练灵活性，线性层分散、依赖常规动态 KV 拼接，缺少 `QKVParallelLinear` / `MergedColumnParallelLinear` 等融合+TP 切分层、缺少静态 `Attention` 注册与量化 `quant_method` 钩子。vLLM 重写模型类正是为了把融合 GEMM、PagedAttention、量化和 `torch.compile` 静态化直接织入网络结构。
>
> 2. **仅省掉重复解析架构与动态导入 Python 模块的开销，绝不会跳过权重读取**：缓存保存的是“配置键 → 模型 `nn.Module` 类对象”的映射，避免重复扫描注册表与 `importlib` 加载大文件；每个新引擎依然会独立实例化空壳并从磁盘加载各自的 GPU 权重张量。
>
> 3. **让深层子模块零显式透传即可拿到配置并完成静态层名注册**：通过线程局部的 `set_current_vllm_config(..., prefix=prefix)`，每一层 `Attention`、量化线性层和编译子图在 `__init__` 期间都能直接读取全局 `VllmConfig`，并把自己的唯一层路径名注册到 `static_forward_context`，为后续 `bind_kv_cache` 和编译图追踪建立静态映射。

[章节目录](../README.md) · [本章概览](../Overview.md) · [下一篇：权重文件与加载流程](02-Weight-Files-and-Loading.md)
