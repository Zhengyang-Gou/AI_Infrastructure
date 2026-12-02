# 05 · Model and Weight Loading

**本章回答：配置、Checkpoint 与显存预算怎样变成可直接执行的 GPU 模型与 KV 存储资源？**

## 1. 职责边界

| 项目 | 契约 |
| --- | --- |
| 输入 | `VllmConfig`、模型配置、本地权重文件；外部交回的 `KVCacheConfig` |
| 输出 | 就绪的 `Worker`/`GPUModelRunner`、装载完权重的模型、可用 KV 字节预算、已绑定 KV 张量与预热完成态 |
| 本章负责 | Worker 设备环境准备、模型架构注册与实例化、权重发现/流式读取/融合映射/后处理、显存探测、KV 物理张量分配与基础 eager 预热 |
| 唯一终点 | 止于执行资源就绪；不展开逐轮请求的输入打包、前向调度与采样计算 |

| 关联内容 | 唯一归属 |
| --- | --- |
| `EngineCore` 按依赖编排初始化调用顺序 | [02 · Engine Core](../02-Engine-Core/README.md) |
| KV 分组、容量公式、块数规划与运行期块借还 | [04 · KV Cache Management](../04-KV-Cache-Management/README.md) |
| 逐轮输入、`BlockTable`、`slot_mapping` 与模型前向 | [06 · Model Execution](../06-Model-Execution/README.md) |
| Attention 物理维度、元数据与 kernel 读写 | [07 · Attention Backend](../07-Attention-Backend/README.md) |
| `torch.compile`、CUDA Graph 捕获/重放与其专用预热 | [09 · Runtime Optimizations](../09-Runtime-Optimizations/README.md) |
| 权重跨 rank 切分、进程组拓扑与多卡协调 | [10 · Distributed Execution](../10-Distributed-Execution/README.md) |

## 2. 篇目与行文结构

先读 [Overview](Overview.md) 建立模型、权重与 KV 存储三条资源线的就绪顺序，再按 01 → 05 顺序深入。每篇 Core-Modules 统一按「核心问题与动机 → 数据与入口 → 主干机制与关键代码 → 避坑点（按需推演） → 性能视角与自测」组织，跨章边界仅在本页与各篇开头交代一次。

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 01 | [Worker 与模型构造](Core-Modules/01-Worker-and-Model-Construction.md) | 设备初始化与基线显存快照、注册表解析与 `vllm_config` 上下文实例化 |
| 02 | [权重文件与加载流程](Core-Modules/02-Weight-Files-and-Loading.md) | `DefaultModelLoader`、分片索引过滤与 `safetensors` 流式迭代器 |
| 03 | [权重映射与后处理](Core-Modules/03-Weight-Mapping-and-Postprocessing.md) | QKV/GateUp 融合映射（`shard_id`）、`AutoWeightsLoader` 与装载后重排 hook |
| 04 | [显存探测与 KV 张量初始化](Core-Modules/04-Memory-Profiling-and-KV-Initialization.md) | `profile_run` 实测非 KV 峰值、`int8` 字节缓冲分配与 `bind_kv_cache` |
| 05 | [基础预热与就绪检查](Core-Modules/05-Eager-Warmup-and-Readiness.md) | `kernel_warmup`、末端采样器缓冲预热、随机种子恢复与就绪验收 |

## 3. 验收

固定主线为单卡、普通文本、非量化、本地 `safetensors`、V1 `GPUModelRunner`、`enforce_eager=True`（见 [总目录 §1](../README.md#1-固定运行配置)）。读完本章应能回答：

- 为什么 vLLM 不直接用 HF `AutoModelForCausalLM.from_pretrained`，而要走自建注册表与 `safetensors` 流式加载？
- 为什么加载时要把 `q_proj`/`k_proj`/`v_proj` 融合成 `qkv_proj`，它对推理性能带来了什么直接收益？
- 为什么 `memory_profiling` 用 `total_consumed + transient_peak_headroom` 统计非 KV 显存，而不单独再减一遍模型权重？
- 为什么底层 KV 存储用 `torch.int8` raw buffer 分配，以及 `bind_kv_cache` 完成了什么？
- 为什么即使设了 `enforce_eager=True`，启动期依然需要跑 `kernel_warmup` 和 `_dummy_sampler_run`？

[源码纵览](../00-Overview.md) · [上一章：KV Cache Management](../04-KV-Cache-Management/README.md) · [下一章：Model Execution](../06-Model-Execution/README.md)
