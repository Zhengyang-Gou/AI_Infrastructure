---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 03-cuda-execution
done: false
---

# 03 · vLLM V1 的 Piecewise CUDA Graph

> **这一篇学完要搞懂：** 为什么引入 Chunked Prefill 后传统 Full CUDA Graph 直接失效，以及 vLLM V1 如何配合 `torch.compile` 按 Attention 边界**切图**实现“混合动态 Batch + 低 Launch 开销”两全其美。
>
> **前置衔接**：本篇涉及 `torch.compile` 抓图与推理引擎混合批处理，可结合 [04 · PyTorch 运行时 / torch.compile](../04-pytorch-runtime/02-Torch-Compile-and-Fusion.md) 与 [04 · Engine 核心机制 / Chunked Prefill](../../../04-Inference-Engines/core-mechanisms/05-Chunked-Prefill.md) 对照阅读。

## 1. 先看一个具体问题

传统 Full CUDA Graph 只能用来跑**纯 Decode Batch**（因为所有请求的 `q_len == 1`，形状规整）。但 vLLM V1 默认全面开启 **Chunked Prefill**，几乎每一步调度出来的都是 **混合 Batch**（比如：1 条 Prefill 切块 512 tokens + 31 条 Decode 各 1 token = 总共 543 tokens）：
- 模型里 90% 的层（RMSNorm、QKV Linear、RoPE、O_proj、MLP SwiGLU）只关心总 Token 数 `num_tokens = 543`，完全不管哪些是 Prefill、哪些是 Decode！
- **唯独 Attention 层**极度依赖每条请求变长的 `seq_lens`、不同的 `block_table` 和复杂的 FlashAttention 变长元数据，导致整模型无法一口气放进一张 Full CUDA Graph！

## 2. 它是怎么工作的？（图切分 + 逐段重放）

vLLM V1 利用 `torch.compile` 的自定义后端，在编译阶段识别出所有的 `unified_attention` 算子作为**切割点（Splitting Ops）**，把一整张 Transformer 计算图切分成一段段静态子图：

```text
原始模型前向:  [Norm -> QKV -> RoPE] -> [Attention 0] -> [O_proj -> MLP -> Norm -> QKV] -> [Attention 1] -> ...
                       │                     │                        │                         │
                 静态子图 0              退出 Graph!              静态子图 1                退出 Graph!
              (仅依赖 num_tokens)      (Eager 动态变长)        (仅依赖 num_tokens)        (Eager 动态变长)
                       ▼                     ▼                        ▼                         ▼
执行主循环:    Graph_0.replay() ──▶  FlashAttn(真实元数据) ──▶ Graph_1.replay() ──▶  FlashAttn(真实元数据) ...
```

**收益算账（32 层模型）**：
- Eager 模式：CPU 需要逐个下发 **~300 个**细碎 Kernel；
- **Piecewise CUDA Graph**：32 层一共只剩 **33 次子图 Replay + 32 次 Attention Eager 调用 = 65 次下发**！把 80% 以上的细碎 Launch 气泡直接抹平，同时 100% 兼容任意 Chunked Prefill / 变长上下文 / 混合 Batch！

## 3. Full CUDA Graph vs Piecewise CUDA Graph 对比

| 模式 | 适用 Batch 类型 | 单步 CPU 下发次数（32 层） | 显存与捕获复杂度 |
| :--- | :--- | :--- | :--- |
| **Eager 模式** | 任意混合 Batch | ~300+ 次（气泡严重） | 最低 |
| **Full CUDA Graph** | 仅纯 Decode（或后端特化支持静态元数据） | **1 次**（极致低延迟） | 需为多档 Batch 捕获整图 |
| **Piecewise CUDA Graph** | **任意混合 Batch（原生兼容 Chunked Prefill）** | ~65 次（大幅消除细碎气泡） | 按 `num_tokens` 档位捕获静态片段，通用性最强 |

> **工程演进（Full + Piecewise 混合派发）**：最新 vLLM V1 通过 `CUDAGraphMode`（如 `FULL_AND_PIECEWISE`）对纯 Decode Batch 自动走 **Full Graph（1 次下发）**，对含 Prefill 的混合 Batch 自动走 **Piecewise Graph**，把两者的优点全吃满！

## 4. 本仓库源码锚点

- 见 [repos/vllm/vllm/v1/cudagraph_dispatcher.py](../../../repos/vllm/vllm/v1/cudagraph_dispatcher.py)（根据当前 Batch 特征在 `FULL` / `PIECEWISE` / `NONE` 之间动态派发运行时模式）与 [repos/vllm/vllm/v1/worker/gpu/cudagraph_utils.py](../../../repos/vllm/vllm/v1/worker/gpu/cudagraph_utils.py)。

## 5. 合上笔记自测

- [ ] 为什么在混合 Batch（同时含 Chunked Prefill 和 Decode）下，MLP 和 QKV Linear 依然可以进静态 CUDA Graph，唯独 Attention 需要被切出来？
- [ ] Piecewise CUDA Graph 把 300 次 Kernel 下发降到 ~65 次，剩下的那 32 次 Eager Attention 为什么通常不会成为 CPU Launch Bound？（提示：Attention 单 Kernel 执行时间比 RMSNorm/Add 长得多，足以掩盖 CPU 下发耗时）
- [ ] vLLM V1 的 `FULL_AND_PIECEWISE` 模式在纯 Decode 步和混合 Prefill+Decode 步分别走哪条路径？
