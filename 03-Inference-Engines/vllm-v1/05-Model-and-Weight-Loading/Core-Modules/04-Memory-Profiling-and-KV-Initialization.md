---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# 04 · 显存探测与 KV 张量初始化

## 1. 核心问题与设计动机

模型加载完成后，GPU 上还剩多少显存可以划给 KV Cache？如果靠纸面公式“总显存 − 模型权重”粗算，一定会漏掉 PyTorch Caching Allocator 碎片、cuBLAS workspace、以及最坏上限（`max_num_batched_tokens`）前向时的瞬时激活峰值，导致服务一上高并发就 OOM；反之如果预留过于保守，又会白白浪费能换取并发吞吐的宝贵 KV 块。

vLLM 的做法是先跑一次上限规模的 dummy `profile_run()` 实测非 KV 显存与瞬时峰值余量，交出精确字节预算给 04 规划块数，再按交回的 `KVCacheConfig` 一次性静态分配 `int8` 字节缓冲并绑定给各 Attention 层。本篇止于 KV 物理存储绑定就绪；容量公式与块借还归 04，后端物理维度归 07。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [worker/utils.py](../../../../repos/vllm/vllm/v1/worker/utils.py) | `request_memory`、`bind_kv_cache` | 计算整进程显存预算、将分配好的 KV 视图绑定到模型层与 Runner |
| [gpu_worker.py](../../../../repos/vllm/vllm/v1/worker/gpu_worker.py) | `determine_available_memory`、`initialize_from_config` | 驱动显存探测计算 KV 字节预算、消费 `KVCacheConfig` |
| [mem_utils.py](../../../../repos/vllm/vllm/utils/mem_utils.py) | `MemorySnapshot`、`memory_profiling` | 采集前后显存快照并核算真实消耗与瞬时峰值余量 |
| [gpu_model_runner.py](../../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `profile_run`、`_allocate_kv_cache_tensors`、`initialize_kv_cache_tensors` | 跑上限规模 dummy 前向、分配底层 `int8` raw buffer 并重解释绑定 |

| 关键口径字段 | 含义 |
| --- | --- |
| `requested_memory` | `ceil(total_memory × gpu_memory_utilization)`，整进程总显存预算上限 |
| `total_consumed` | 初始空闲显存 − 探测后空闲显存（已包含模型权重与常驻框架分配） |
| `transient_peak_headroom` | 探测期间 `torch_peak - torch_allocated`，代表瞬时激活峰值余量 |
| `non_kv_cache_memory` | `total_consumed + transient_peak_headroom`，本地口径下的全部非 KV 成本 |
| `available_kv_cache_memory_bytes` | 扣除 `non_kv_cache_memory` 与图捕获估算后，可交出的 KV 字节预算 |

## 3. 主干机制与关键代码

### 3.1 `gpu_memory_utilization` 乘的是 GPU 总显存，空闲不足即启动拦截

`request_memory()` 用总显存（而非当前剩余显存）乘以利用率确定预算，若当前空闲显存已低于该预算直接抛出 `ValueError` 快速失败：

```python
# 文件：vllm/v1/worker/utils.py
# 类：无（模块级函数）
# 函数：request_memory
# 源码范围：L409–L429（连续节选）
def request_memory(init_snapshot: MemorySnapshot, cache_config: CacheConfig) -> int:
    """
    Calculate the amount of memory required by vLLM, then validate
    that the current amount of free memory is sufficient for that.
    """
    requested_memory = math.ceil(
        init_snapshot.total_memory * cache_config.gpu_memory_utilization
    )

    if init_snapshot.free_memory < requested_memory:
        raise ValueError(
            f"Free memory on device {init_snapshot.device_} "
            f"({format_gib(init_snapshot.free_memory)}/"
            f"{format_gib(init_snapshot.total_memory)} GiB) on startup "
            f"is less than desired GPU memory utilization "
            f"({cache_config.gpu_memory_utilization}, "
            f"{format_gib(requested_memory)} GiB). Decrease GPU memory "
            f"utilization or reduce GPU memory used by other processes."
        )

    return requested_memory
```

### 3.2 `memory_profiling` 用上限 dummy 实测非 KV 峰值，避免重复扣减权重

`determine_available_memory()` 在 `memory_profiling` 上下文里执行 `model_runner.profile_run()`（按 `max_num_batched_tokens` 上限跑一轮 dummy 前向并清理临时张量）。本地口径用 `total_consumed + transient_peak_headroom` 核算非 KV 显存，再从 `requested_memory` 中扣除它与 CUDA Graph 估算值：

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：determine_available_memory
# 源码范围：L498–L504（连续节选）
# Execute a forward pass with dummy inputs to profile the memory usage
# of the model.
with memory_profiling(
    self.init_snapshot,
    weights_memory=int(self.model_runner.model_memory_usage),
) as profile_result:
    self.model_runner.profile_run()
```

```python
# 文件：vllm/utils/mem_utils.py
# 类：无（模块级函数）
# 函数：memory_profiling
# 源码范围：L317–L326（连续节选）
result.total_consumed = (
    result.before_create.free_memory - result.after_profile.free_memory
)

# total_consumed already covers persistent torch allocations; add only the
# transient peak headroom to avoid double-counting.
result.transient_peak_headroom = (
    result.after_profile.torch_peak - result.after_profile.torch_allocated
)
result.non_kv_cache_memory = result.total_consumed + result.transient_peak_headroom
```

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：determine_available_memory
# 源码范围：L544–L548（连续节选）
self.available_kv_cache_memory_bytes = (
    self.requested_memory
    - profile_result.non_kv_cache_memory
    - cudagraph_memory_estimate_applied
)
```

### 3.3 按外部 `KVCacheConfig` 分配 `int8` 底层字节缓冲，重解释视图后绑定各层

收到 04 规划好的 `KVCacheConfig` 后，`_allocate_kv_cache_tensors()` 按字节大小分配 `torch.int8` 连续内存（支持打包共享 backing buffer 或逐配置分配），经后端重解释为所需 dtype/shape 视图，最后通过 `bind_kv_cache()` 挂接到 Runner 与 `static_forward_context` 中的各 Attention 层：

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：_allocate_kv_cache_tensors
# 源码范围：L7317–L7334（连续节选）
kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
packed_backing: torch.Tensor | None = None
for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
    if kv_cache_tensor.block_stride > 0:
        # Allocate once; all packed tensors alias the same backing.
        if packed_backing is None:
            packed_backing = torch.zeros(
                kv_cache_tensor.size,
                dtype=torch.int8,
                device=self.device,
            )
        tensor = packed_backing
    else:
        tensor = torch.zeros(
            kv_cache_tensor.size, dtype=torch.int8, device=self.device
        )
    for layer_name in kv_cache_tensor.shared_by:
        kv_cache_raw_tensors[layer_name] = tensor
```

```python
# 文件：vllm/v1/worker/gpu_model_runner.py
# 类：GPUModelRunner
# 函数：initialize_kv_cache_tensors
# 源码范围：L7577–L7586（连续节选）
num_attn_module = (
    2 if self.model_config.hf_config.model_type == "longcat_flash" else 1
)
bind_kv_cache(
    kv_caches,
    self.compilation_config.static_forward_context,
    self.kv_caches,
    num_attn_module,
)
return kv_caches
```

## 4. 避坑点与最小预算算例

假设总显存 `20 GiB`、`gpu_memory_utilization=0.8`（eager 模式无图预算）：

```text
requested_memory = 20 × 0.8 = 16 GiB
快照实测 total_consumed = 7 GiB，transient_peak_headroom = 1 GiB
non_kv_cache_memory = 7 + 1 = 8 GiB（已含权重，不再重复扣减）
可交出的 KV 预算 = 16 - 8 = 8 GiB
```

**容易误解的点：**
- **绝不能再单独减去一遍 `weights_memory`**：`total_consumed` 已包含模型权重与所有常驻分配，`weights_memory` 在此处仅用于诊断日志。
- **显式设置 `kv_cache_memory_bytes` 依然会跑 `profile_run()`**：它只是跳过自动字节预算推导，并非完全跳过启动期模型探测。
- **`torch.int8` 分配 ≠ INT8 KV 计算**：`int8` 仅用于按字节精确申请原始连续显存，不代表计算精度。
- **`bind_kv_cache` 只是静态绑定存储引用**：它不涉及具体 token 的 KV 写入，也不构造请求级 `block_table`。

## 5. 性能视角与自测

- **上限实测法是线上高利用率不 OOM 的核心保障**：调大 `max_num_batched_tokens` 会直接推高 `profile_run` 的 `transient_peak_headroom`（激活峰值变大），从而相应压缩 KV 块数；理解这个反比关系，才能在压测调参时精准权衡“单步 Prefill 吞吐”与“最大并发 KV 容量”。
- **为什么 `gpu_memory_utilization` 调到 0.90–0.95 对 Decode 吞吐收益极大**：模型权重与激活峰值是固定成本，多挤出来的每 1 GiB 显存几乎 100% 全部变成额外 KV 块，直接放大最大并发 batch size，把 Memory-bound 的 Decode 推向更高的算术强度。
- **`int8` 字节级统一分配兼容混合架构与跨层打包**：用字节数组加视图切片取代逐层硬编码张量，既消除运行期 `cudaMalloc` 碎片，又天然支撑混合缓存（FullAttention + SlidingWindow / Mamba）或 NVFP4 等非对称打包布局。

**自测思考：**
1. 为什么在 `determine_available_memory()` 中扣减 `non_kv_cache_memory` 后不能再减去 `weights_memory`？
2. 如果把 `max_num_batched_tokens` 从 2048 调大到 16384，在显存不变的前提下，可用 KV 块数为什么通常会下降？
3. 为什么 vLLM 在底层选择先分配 `dtype=torch.int8` 的连续 raw buffer，再由后端重解释为具体视图？

> [!note]- 参考答案
>
> 1. **否则会造成模型权重被双重扣减，严重少算 KV 容量**：`total_consumed = before_create.free_memory - after_profile.free_memory`，而 `before_create` 是在加载权重之前拍下的 `init_snapshot`，因此 `total_consumed`（进而 `non_kv_cache_memory`）已经天然包含了 GPU 上的全部模型权重与常驻框架显存。`weights_memory` 传入此处仅用于打印诊断信息。
>
> 2. **上限规模 dummy 前向的瞬时激活峰值变大，挤占了 KV 字节预算**：`profile_run()` 会按照 `max_num_batched_tokens` 的上限 token 数跑一轮假前向；把上限从 2048 扩大到 16384，logits、MLP 中间激活和临时 workspace 的峰值显存（`transient_peak_headroom`）会成倍增长，导致 `non_kv_cache_memory` 变大、最终 `available_kv_cache_memory_bytes` 与可分出的 KV 块数相应下降。
>
> 3. **以字节为最小粒度解耦“静态大块分配”与“后端物理布局”**：不同 Attention 后端与混合缓存架构（FullAttention、SlidingWindow、Mamba、NVFP4 打包量化）对 KV 张量的 dtype、shape 和对齐方式各不相同。先按规划好的精确字节数一次性申请 `torch.int8` 连续显存（支持跨层共享 backing buffer），再交给各后端零拷贝 `.view()` 成各自所需的 dtype/shape，既杜绝运行期显存碎片，又彻底隔离了分配器与算子布局细节。

[章节目录](../README.md) · [上一篇：权重映射与后处理](03-Weight-Mapping-and-Postprocessing.md) · [下一篇：基础预热与就绪检查](05-Eager-Warmup-and-Readiness.md)
