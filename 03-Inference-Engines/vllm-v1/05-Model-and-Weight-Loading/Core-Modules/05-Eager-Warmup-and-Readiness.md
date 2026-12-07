---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# 05 · 基础预热与就绪检查

## 1. 核心问题与设计动机

即便关闭了 `torch.compile` 和 CUDA Graph（`enforce_eager=True`），如果直接把第一条线上用户请求放进刚加载完的模型，首字延迟（TTFT）依然会出现严重毛刺：底层算子首次调用可能触发 JIT/Triton 编译、cuBLAS 启发式算法搜索与 PyTorch 显存池扩容；此外，启动期的 dummy 探测与预热还会消耗随机数状态，破坏后续采样的可复现性。

`Worker.compile_or_warm_up_model()` 在资源装配的最后一站执行 `kernel_warmup`、末端采样器最大规模预热，并在收尾处重置随机种子。本篇止于基础 eager 路径就绪验收；`torch.compile` 与 CUDA Graph 捕获/重放归 09。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [gpu_worker.py](../../../../repos/vllm/vllm/v1/worker/gpu_worker.py) | `Worker.compile_or_warm_up_model` | 组织算子预热、按配置决定是否图捕获、执行末端缓冲预热与种子复位 |
| [gpu_model_runner.py](../../../../repos/vllm/vllm/v1/worker/gpu_model_runner.py) | `_dummy_run`、`_dummy_sampler_run` | 运行最大并发形状的 dummy 前向与采样以触发缓冲初始化 |
| [kernel_warmup.py](../../../../repos/vllm/vllm/model_executor/warmup/kernel_warmup.py) | `kernel_warmup` | 统一触发模型执行依赖的底层自定义算子预热与调优 |

## 3. 主干机制与关键代码

### 3.1 `enforce_eager=True` 跳过图捕获，但依然执行底层 `kernel_warmup`

进入 `compile_or_warm_up_model()` 后，无论是否启用 CUDA Graph，都会先调用 `kernel_warmup(self)` 完成底层算子初始化与调优；只有 `enforce_eager=False` 时才会进入 `capture_model()`：

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：compile_or_warm_up_model
# 源码范围：L711–L717（连续节选）
# Warmup and tune the kernels used during model execution before
# cuda graph capture.
kernel_warmup(self)

cuda_graph_memory_bytes = 0
if not self.model_config.enforce_eager:
    cuda_graph_memory_bytes = self.model_runner.capture_model()
```

### 3.2 按最大并发请求规模预热末端采样器缓冲，消除首请求毛刺

在单卡（PP 末段）V1 路径中，Worker 取 `min(max_num_seqs, max_num_batched_tokens)` 作为上限规模，以 `CUDAGraphMode.NONE` 跑一次 `_dummy_run()` 与 `_dummy_sampler_run()`，提前分配并热身 logits / sampler 相关的最大形状临时缓冲：

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：compile_or_warm_up_model
# 源码范围：L802–L816（连续节选）
max_num_reqs = min(
    self.scheduler_config.max_num_seqs,
    self.scheduler_config.max_num_batched_tokens,
)

# We skip EPLB here since we don't want to record dummy metrics
hidden_states, last_hidden_states = self.model_runner._dummy_run(
    num_tokens=max_num_reqs,
    skip_eplb=True,
    cudagraph_runtime_mode=CUDAGraphMode.NONE,
)
if self.model_runner.is_pooling_model:
    self.model_runner._dummy_pooler_run(hidden_states)
else:
    self.model_runner._dummy_sampler_run(hidden_states=last_hidden_states)
```

### 3.3 复位随机种子并收尾，确保启动探测不污染用户采样起点

启动阶段的权重初始化、显存探测与 dummy 采样可能推进随机数生成器状态，因此末尾必须调用 `set_random_seed()` 将 RNG 复位回配置起点，再开启配置对应的监控/GC 设置并返回 `CompilationTimes` 计时对象：

```python
# 文件：vllm/v1/worker/gpu_worker.py
# 类：Worker
# 函数：compile_or_warm_up_model
# 源码范围：L818–L820（连续节选）
# Reset the seed to ensure that the random state is not affected by
# the model initialization and profiling.
set_random_seed(self.model_config.seed)
```

## 4. 避坑点与本章就绪检查清单

| 核对点 | 就绪证据 | 不能仅凭什么误判 |
| --- | --- | --- |
| `Worker.device` 与 `model_runner` | 设备绑定完成，选中 V1 `GPUModelRunner` | 权重已装载 |
| `DefaultModelLoader` 返回 | 必需参数通过映射校验并完成 `process_weights_after_loading` | 目录里有 `.safetensors` |
| `determine_available_memory` | 交出扣除权重与激活峰值后的 KV 字节预算 | GPU 总显存够大 |
| `bind_kv_cache` | `static_forward_context` 中各 Attention 层取得 KV 视图 | 仅算出 `num_blocks` |
| `compile_or_warm_up_model` | 完成 `kernel_warmup`、末端缓冲热身与种子复位 | 真实请求正确性与吞吐达标 |

**容易误解的点：**
- **方法名带 `compile` ≠ 必然执行了 `torch.compile` 或 CUDA Graph**：固定配置 `enforce_eager=True` 明确跳过了 `capture_model()`。
- **`profile_run` 与基础预热解决的不是同一件事**：`profile_run` 发生在 KV 分配**之前**，目的是测出最大激活峰值；`compile_or_warm_up_model` 发生在 KV 绑定**之后**，目的是热身真实算子与最大形状采样缓冲。
- **重置随机种子 ≠ 跨硬件/跨并发逐位确定**：它仅消除了启动探测对 RNG 起点的扰动，浮点并行归约顺序与动态批大小仍可能引入微小数值差异。

## 5. 性能视角与自测

- **把冷启动毛刺消化在就绪探针之前**：线上服务在 Readiness Probe 放行流量前完成 `kernel_warmup` 与 `_dummy_sampler_run`，能把首条真实请求的 TTFT 尖峰（常见从数秒降到几十毫秒）彻底挡在上线之前，同时在 Benchmark 时避免把首次 JIT 耗时误算进 P99。
- **用 `skip_eplb=True` 防止预热污染线上统计**：注释直接点出跳过 MoE 专家负载均衡统计（EPLB），避免 dummy token 的虚假路由分布误导真实运行期的专家重排策略。
- **为 09 编译与图捕获铺平前置条件**：即便在开启 CUDA Graph 的生产模式下，`kernel_warmup` 也必须先于 `capture_model()` 执行——因为 CUDA Graph 捕获期间不允许触发动态 JIT 编译或 cuBLAS workspace 懒初始化。

**自测思考：**
1. 同样是跑 dummy 前向，04 篇的 `profile_run()` 和本篇的 `compile_or_warm_up_model()` 为什么必须一前一后跑两遍，而不能合并成一次？
2. 为什么在开启 CUDA Graph 时，`kernel_warmup(self)` 必须严格排在 `capture_model()` 之前？
3. 在做 vLLM Benchmark 压测时，如果忘记跳过或未等待服务预热完成，哪些指标会失真最严重？

> [!note]- 参考答案
>
> 1. **存在“先测峰值定容量 → 分配绑定 KV → 再用真 KV 热身/捕图”的硬依赖**：`profile_run()` 跑在 KV 物理张量分配**之前**，此时还没有 KV Cache，它的职责是以 `max_num_batched_tokens` 规模实测出激活峰值以便划出 KV 显存；而 `compile_or_warm_up_model()` 跑在 KV 分配并 `bind_kv_cache()` **之后**，此时才能真正走通含 KV 读写的算子预热、最大并发采样缓冲热身以及 CUDA Graph 捕获，二者阶段前提不同，无法合并。
>
> 2. **CUDA Graph 捕获期间严禁动态分配与懒初始化**：`cudaStreamBeginCapture` 期间只允许录制确定性的 GPU Kernel 调用，如果算子在捕获过程中才首次触发 Triton/JIT 编译、cuBLAS handle/workspace 懒初始化或显存池动态扩容，会直接导致图捕获报错失败或捕获出低效路径。因此必须先在常规 eager 模式下通过 `kernel_warmup()` 把所有内核与工作区准备妥当。
>
> 3. **首字延迟（TTFT）、P99 尾延迟与短时吞吐均会严重失真**：若在服务尚未完成预热（或 Benchmark 自身未跑 warmup 轮次）就计入统计，首批请求的耗时中会混入秒级的 JIT 编译、算子调优、Tokenizer/模板冷启动与连接建立开销，导致平均 TTFT 和 P99/P999 尾延迟暴涨数倍，彻底掩盖真实稳态推理性能。

[章节目录](../README.md) · [上一篇：显存探测与 KV 张量初始化](04-Memory-Profiling-and-KV-Initialization.md) · [下一章：Model Execution](../../06-Model-Execution/README.md)
