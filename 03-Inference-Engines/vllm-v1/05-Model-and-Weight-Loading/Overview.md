---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# Model and Weight Loading Overview

**Model and Weight Loading 是 vLLM V1 的执行侧资源装配线。** 它把静态配置与磁盘上的 Checkpoint 变成常驻 GPU 的融合权重模型，通过实测峰值激活确定可用 KV 字节预算，再一次性静态分配并绑定 KV 显存、完成冷启动预热。

## 1. 三条资源装配线与组件分工

```text
【1. 模型构造】VllmConfig / HF config → ModelRegistry 解析架构 → 实例化 vLLM nn.Module（空参数容器）
【2. 权重装载】本地 safetensors → 流式 (name, tensor) → WeightsMapper 融合路由 → copy_ + 装载后重排
【3. 缓存与预热】dummy profile_run 实测非 KV 峰值 → 交出字节预算
                 → 外部规划交回 KVCacheConfig → 静态分配 int8 raw buffer 并绑定层 → kernel/sampler 预热
```

| 核心组件 | 职责 |
| --- | --- |
| `Worker` | 初始化本地 CUDA 环境、基线显存快照，编排加载、显存探测、KV 分配与基础预热 |
| `GPUModelRunner` | 持有模型与 KV 引用，调用加载器并执行 `profile_run`、`_allocate_kv_cache_tensors` 与 dummy 预热 |
| `ModelRegistry` | 将 HF `architectures` 解析为支持融合层与 PagedAttention 的 vLLM 模型实现类 |
| `BaseModelLoader` / `DefaultModelLoader` | 统一“构造 → 流式读取 → 装载校验 → 后处理 → `eval()`”模板与分片文件发现 |
| `AutoWeightsLoader` / `WeightsMapper` | 模块树递归路由、QKV/GateUp 融合片段映射（`shard_id`）与专用参数加载器派发 |
| `MemorySnapshot` / `memory_profiling` | 采集前后显存快照与瞬时峰值余量，输出可用于 KV 的准确字节预算 |

## 2. 启动阶段的渐进就绪状态

| 阶段 | 已具备资源 | 尚不能据此断定 |
| --- | --- | --- |
| `init_device` 完成 | CUDA 设备、基线显存快照与空 `GPUModelRunner` | 模型与权重已加载 |
| `initialize_model` 完成 | 模块树与各层空参数容器 | Checkpoint 数值已写入 |
| `load_model` 返回 | 权重融合拷贝、缺失检查、后处理完成且处于 `eval()` | KV 存储容量已规划或分配 |
| `determine_available_memory` 完成 | 扣除权重与激活峰值后的可用 KV 字节预算 | 块池与物理 KV 张量已创建 |
| `initialize_kv_cache` 完成 | GPU KV 大张量已分配并经 `bind_kv_cache` 挂到各层 | 首次算子 JIT 与采样缓冲已预热 |
| `compile_or_warm_up_model` 返回 | 基础算子、末端采样缓冲就绪且随机种子已复位 | 已处理任何用户请求 |

## 3. 必须分清的四组概念

- **`hf_config` vs Checkpoint**：前者仅描述网络结构、层数与架构名；后者才承载真实权重张量。
- **融合片段 `shard_id` vs TP rank**：`q`/`k`/`v` 的 `shard_id` 标识同一融合参数内部的不同投影切片，单卡 `TP=1` 同样存在，与多卡张量并行切分不是一回事。
- **`gpu_memory_utilization` vs KV 占总显存比例**：利用率乘的是总显存得出整进程总预算 `requested_memory`，KV 可用字节还要从中扣除权重、CUDA 上下文与最坏激活峰值。
- **`int8` raw buffer vs INT8 KV 量化**：底层按字节分配 `torch.int8` 连续内存，再按后端约定重解释为 FP16/BF16/FP8 视图，不代表推理一定用 INT8 KV 计算。

## 4. 启动装配的核心性能取舍

1. **为什么加载期就把 Q/K/V 和 Gate/Up 权重物理融合成单一大张量**：把 3 次小投影和 2 次 FFN 门控投影合并成 1 次大 GEMM，运行期不仅砍掉 60% 的线性层 Kernel Launch，还让输入激活只需从 HBM 读 1 遍而非 3 遍，在 Memory-bound 的 Decode 阶段收益巨大。
2. **为什么用 `safetensors` 流式迭代 + 一次离线后处理**：流式逐张量读取避免 `torch.load` 把整份 Checkpoint 完整解包进 CPU 内存导致 2× RAM 峰值；重量级的量化重排/格式打包在启动期一次性跑完，换取运行期零额外开销。
3. **为什么用实测 `profile_run` 而非理论公式估算显存**：PyTorch 显存池碎片、cuBLAS workspace 与框架上下文无法靠纸面公式精确算出；实测上限负载的峰值激活余量，既最大化 KV 并发块数，又守住运行期不 OOM 的底线。

## 5. 阅读路线

按顺序深入：[01 构造](Core-Modules/01-Worker-and-Model-Construction.md) → [02 文件加载](Core-Modules/02-Weight-Files-and-Loading.md) → [03 权重映射与后处理](Core-Modules/03-Weight-Mapping-and-Postprocessing.md) → [04 显存探测与 KV](Core-Modules/04-Memory-Profiling-and-KV-Initialization.md) → [05 基础预热](Core-Modules/05-Eager-Warmup-and-Readiness.md)，随后进入 [06 · Model Execution](../06-Model-Execution/README.md)。

[返回章节目录](README.md) · [开始阅读 Core 01](Core-Modules/01-Worker-and-Model-Construction.md)
