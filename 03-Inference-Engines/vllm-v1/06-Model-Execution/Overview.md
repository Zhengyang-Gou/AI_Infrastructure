---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 06-Model-Execution
done: false
---

# Model Execution Overview

**Model Execution 是 vLLM V1 把“调度计划”真正变成“GPU 前向与采样输出”的单步执行引擎。** 它在 Worker 侧长期驻留持久化批次状态（Persistent Batch），用差量更新 + 预分配锁页缓冲压扁每轮 CPU/H2D 开销，再通过两阶段 `execute_model()` / `sample_tokens()` 协议完成前向、末位 Logits 切片与受控同步回传。

## 1. 单步执行流水线与组件分工

```text
【阶段 A：execute_model(scheduler_output)】
  SchedulerOutput (差量指令)
    → _update_states(): 删除退场/未调度请求 → 追加新块与新请求 → condense 压缩空洞
    → _prepare_inputs(): 先异步拷贝 BlockTable → index_select 抽 input_ids → GPU Triton 算 slot_mapping
    → set_forward_context() + _model_forward(): 隐藏状态 [T, H]
    → hidden_states[logits_indices] → compute_logits(): 仅对每条请求末位算 [B, V]
    → 暂存 ExecuteModelState，返回 None

【阶段 B：sample_tokens(grammar_output)】
  ExecuteModelState + 可选 grammar_output
    → apply_grammar_bitmask() → _sample() 产出 GPU sampled_token_ids
    → _bookkeeping_sync(): 同步模式 D2H 取回 token 并写回 Worker 缓存；异步模式留 GPU 避免同步
    → 返回 ModelRunnerOutput / AsyncGPUModelRunnerOutput
```

| 核心组件 | 职责 |
| --- | --- |
| `UniProcExecutor` / `Worker` | 承接 `EngineCore` 的两阶段 RPC 调用，在 `@torch.inference_mode()` 下转发给 `GPUModelRunner` |
| `CachedRequestState` / `InputBatch` | Worker 侧持久保存的请求缓存与连续批次数组，用差量更新替代每步全量重传与重拼 |
| `CpuGpuBuffer` | 预分配的 CPU Pinned Memory + GPU 镜像缓冲 + 零拷贝 NumPy 视图，支撑异步 H2D |
| `BlockTable` / `_compute_slot_mapping_kernel` | 维护每条请求的物理块表，并在 GPU 上用 Triton Kernel 直接计算 token → 物理槽位映射 |
| `ForwardContext` / `set_forward_context` | 通过上下文管理器隐式注入 `attn_metadata`、`slot_mapping` 与图执行模式，保持模型 `forward()` 签名干净 |
| `ExecuteModelState` | 暂存阶段 A 产出的 `logits`、`hidden_states` 等瞬时状态，供阶段 B `sample_tokens()` 消费后立即清空 |

## 2. 必须分清的四组概念

- **`self.requests` vs `self.input_batch`**：`self.requests` 按 `req_id` 保存所有在途请求（含本轮被暂停或抢占后仍保留状态的请求）的完整缓存；`self.input_batch` 只保存**当前步参与计算**的紧凑连续行数组（索引 `0..num_reqs-1`）。
- **物理块表 `block_table` vs `slot_mapping`**：`block_table` 是请求级二维表 `[num_reqs, max_blocks]`，供 Attention 读取历史 KV；`slot_mapping` 是 token 级一维表 `[num_tokens]`，供 `reshape_and_cache` 把本轮新算出的 K/V 散写到具体槽位。
- **`hidden_states` `[T, H]` vs `logits` `[B, V]`**：Chunked Prefill 下单步总 token 数 $T$ 远大于请求数 $B$；模型只在最后把每条请求的末位 token 切出来过 `lm_head`，绝不对所有 $T$ 个 prompt token 算大词表 Logits。
- **Chunked Prefill 局部请求的 `discard_request_mask`**：未算完 Prompt 的请求为了批次逻辑统一仍会切出末位并走完采样，但最终在 `_bookkeeping_sync()` 中按掩码清空其采样结果，不产生真实输出 token。

## 3. 执行侧的核心性能取舍

1. **为什么 V1 要在 Worker 侧维护 Persistent Batch**：连续两步 Decode 的请求集合高度重合；若像 V0 那样每步重传全量 prompt token 和完整 block table，Python 序列化与 CPU 拷贝会直接拖垮 Decode 吞吐。V1 改为只在 Worker 缓存状态、每步只传差量，换取微秒级 CPU 准备开销。
2. **为什么 `slot_mapping` 挪到 GPU Triton Kernel 计算**：`block_table` 先异步 H2D，随后在 GPU 上并行算出所有 token 的 `slot_mapping` 并把尾部填成 `PAD_SLOT_ID`，既消除了 CPU 端大循环，又天然对齐 CUDA Graph 的固定长度要求。
3. **为什么拆成 `execute_model()` + `sample_tokens()` 两阶段**：当启用结构化输出（Guided Decoding）时，CPU 构造下一轮 Grammar Bitmask 需要时间；拆成两阶段后，`EngineCore` 可以在 GPU 跑模型前向的同时在 CPU 并发算 Bitmask，再把掩码交给 `sample_tokens()`，隐藏同步等待。

## 4. 阅读路线

按顺序深入：[01 · Persistent Batch 与输入张量准备](Core-Modules/01-Persistent-Batch-and-Input-Preparation.md) → [02 · ForwardContext 与两阶段采样交接](Core-Modules/02-Forward-Context-and-Two-Phase-Sampling.md)，随后进入 [07 · Runtime Optimizations](../07-Runtime-Optimizations/README.md)。

[返回章节目录](README.md) · [开始阅读 Core 01](Core-Modules/01-Persistent-Batch-and-Input-Preparation.md)
