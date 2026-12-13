---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 04-pytorch-runtime
done: false
---

# 02 · torch.compile 与算子融合

> **这一篇学完要搞懂：** PyTorch Eager 为什么会把带宽浪费在中间张量读写上、`TorchDynamo → FX Graph → TorchInductor → Triton` 每一步具体干了什么，以及什么是 **Guard（守卫）** 与 **Graph Break（图断裂）**。

## 1. 先看一个具体问题

手写一个 RMSNorm 或 SwiGLU（`silu(x) * y`），在 PyTorch Eager 模式下会被逐行拆成 4–5 个独立小 Kernel（平方、均值、开方、除法、乘权重）：
- 每个小 Kernel 都要把中间张量**完整写回 HBM，下一个 Kernel 再从 HBM 读回来**——在 Memory Bound 场景下，宝贵的 HBM 带宽全烧在了无意义的中间读写上，外加 5 倍的 Kernel Launch 开销！

## 2. 它是怎么工作的？（从 Python 字节码到融合 Triton Kernel）

`torch.compile` 并不是简单的宏替换，而是由 **前端抓图（TorchDynamo）** + **后端编译融合（TorchInductor）** 两段接管执行：

```text
Python 模型代码 (Eager forward)
    │
    ▼ 1. TorchDynamo（CPython PEP 523 Frame Evaluation Hook 拦截 Python 字节码）
       ├─ 符号追踪张量运算，抽取出静态计算图 FX Graph
       └─ 同时生成一组 Guard（守卫条件：检查输入 dtype / device / 维度约束是否还成立）
    │
    ▼ 2. AOTAutograd（推理期仅走前向图归一化，将复杂算子拆解为标准 Prim/ATen 原语）
    │
    ▼ 3. TorchInductor（编译器后端：Loop-level 垂直融合 & 水平融合）
       └─ 把连续逐元素/归约算子合并到同一个循环里
    │
    ▼ 4. 代码生成：自动吐出融合后的 Triton Kernel（+ 调优后的 cuBLAS GEMM）
       └─ 中间结果留在寄存器/SRAM 一趟流过，只读写 HBM 1 次！
```

### 2.1 必须吃透的两个核心机制：Guard 与 Graph Break

1. **Guard（守卫）与重编译（Recompilation）**：
   - Dynamo 编译出的图依赖当时的输入假设（比如 `x.dtype == bf16`、`x.shape[1] == 4096`）。
   - 下次调用函数前，Dynamo 先用极轻量的 C++ 检查这组 **Guard**：全通过 → 直接复用编译好的机器码；有一条不满足（例如 Batch 大小变了却没标动态维度）→ 触发昂贵的**重新编译**！因此推理引擎会对 `num_tokens` 调用 **`torch._dynamo.mark_dynamic()`**，生成支持符号动态长度的通用图。
2. **Graph Break（图断裂）**：
   - 当 Dynamo 追踪字节码时遇到**无法静态追踪的 Python 逻辑**——最典型的是**数据依赖分支**（`if tensor.item() > 0:`）、不支持的第三方 C 扩展、或带副作用的 `print()`——Dynamo 无法把后续代码继续放进同一张图里；
   - 于是它被迫**把计算图在这里一刀劈开**：前一半编译成 Subgraph 1 → 退回 Python Eager 跑掉那段不可追踪代码 → 后一半再编成 Subgraph 2！
   - **危害**：跨断点的算子**彻底丧失融合机会**，且打断了全图 CUDA Graph 捕获！排查时可用 `TORCH_LOGS="graph_breaks"` 或 `fullgraph=True` 强制暴露断点。

### 2.2 在 vLLM V1 里的核心用法
1. **自动融合碎片算子**：把模型里零散的 RMSNorm + Residual Add、RoPE、SwiGLU 融合成少数高效 Triton Kernel；
2. **主动切分图配合 Piecewise CUDA Graph**：vLLM 故意用 `splitting_ops=["vllm.unified_attention_with_output"]` 把整张 FX Graph 在 Attention 处切开——Attention 走原生 FlashAttention/FlashInfer 动态算子，前后静态子图直接交给 **Piecewise CUDA Graph** 捕获重放（详见 [03 · Piecewise CUDA Graph](../03-cuda-execution/03-Piecewise-CUDA-Graph.md)）；
3. **冷启动代价**：首次编译耗时秒～分钟级，生产环境依赖 vLLM 的磁盘编译缓存复用。

## 3. Eager vs `torch.compile` 对比

| 维度 | PyTorch Eager | `torch.compile`（Dynamo + Inductor） |
| :--- | :--- | :--- |
| **中间激活张量** | 每个小算子都要写回 HBM 再读出 | **融合在寄存器/SRAM 内一趟流过** |
| **Python / Launch 开销** | 每算子一次分发与发射 | 多算子合成单 Kernel，发射次数大减 |
| **启动耗时** | 极快 | 首次编译慢（可持久化缓存复用） |
| **动态形状与控制流** | 原生任意支持 | 需 `mark_dynamic` 防重编译，需避免非预期 **Graph Break** |

## 4. 合上笔记自测

- [ ] 为什么把 `RMSNorm + Residual Add` 融合成一个 Kernel 能大幅提速？
- [ ] 什么是 **Guard（守卫）**？如果在推理里每步的 `num_tokens` 都在变却不做 `mark_dynamic`，会发生什么？
- [ ] 什么是 **Graph Break（图断裂）**？如果在 `forward()` 里混入 `if tensor.item() > 0:` 会对 `torch.compile` 造成什么后果？

> [!note]- 参考答案
>
> 1. **算量没变，但大幅砍掉了 HBM 读写趟数与 Kernel Launch 开销**：`RMSNorm` 和 `Residual Add` 都是典型的 Memory-Bound 算子；融合后输入只从 HBM 读 1 次、残差相加与归一化全在片上寄存器/SRAM 一趟做完再写回 HBM 1 次，有效带宽需求直接减半以上。
>
> 2. **Guard 是编译缓存的生效前提检查；未标动态维度会触发反复重编译**：Dynamo 每次都会把新来的具体 `num_tokens` 当静态常量编进 Guard，一旦下一轮 token 数变了，Guard 校验失败就会重新编译（超过 `recompile_limit` 后甚至直接退回慢速 Eager 模式）。
>
> 3. **Graph Break 是 Dynamo 遇到无法静态追踪的 Python 操作时把计算图劈成多段**：`if tensor.item() > 0:` 依赖 GPU 运行期数值才能决定走哪条分支，Dynamo 只能在此处切开计算图退回 Python Eager 执行，导致断点前后的算子无法跨界融合、同时破坏整图 CUDA Graph 捕获。

[返回专题目录](README.md) · [上一篇：PyTorch Caching Allocator 与显存碎片](01-PyTorch-Caching-Allocator.md) · [下一模块：03 · Kernels & Optimization](../../../03-Kernels-and-Optimization/README.md)
