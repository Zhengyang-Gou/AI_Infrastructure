---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 03-pytorch-runtime
done: false
---

# 02 · torch.compile 与算子融合

> **这一篇学完要搞懂：** `torch.compile` 底层怎么把一连串逐元素 Python 算子融合成单个 Triton Kernel，从而同时消灭 Python 调度开销和多余的 HBM 读写。

## 1. 先看一个具体问题

手写一个 RMSNorm 或 SwiGLU（`silu(x) * y`），在 PyTorch Eager 模式下要拆成 4~5 个独立小 Kernel（乘、求均值、开方、除、再乘）：
- 每个小 Kernel 都要把中间张量**完整写回 HBM，下一个 Kernel 再从 HBM 读回来**——在 Memory Bound 场景下，HBM 带宽全浪费在了无意义的中间读写上！

## 2. 它是怎么工作的？

`torch.compile` 分两段接管执行：

```text
Python 模型代码 ──▶ TorchDynamo (字节码拦截，抓出计算图 FX Graph)
                        │
                        ▼
                   TorchInductor (编译器后端：自动做垂直/水平算子融合)
                        │
                        ▼
                   自动生成融合后的 Triton Kernel（数据留在 SRAM/寄存器一趟算完，只读写 HBM 一次！）
```

- **在 vLLM V1 里的核心作用**：
  1. 把模型里大量零散的 Norm / RoPE / 激活 / 残差加法自动融合成少数高效 Kernel；
  2. 配合自定义图切分（Graph Splitting），在 Attention 算子处切开图，把剩下的静态子图直接交给 **Piecewise CUDA Graph** 捕获重放；
  3. 代价是**首次启动存在冷编译耗时**（vLLM 通过磁盘编译缓存缓解）。

## 3. Eager vs `torch.compile` 对比

| 维度 | PyTorch Eager | `torch.compile`（Inductor） |
| :--- | :--- | :--- |
| **中间激活张量** | 每个小算子都要落盘到 HBM 再读回 | **融合在寄存器/SRAM 内一趟流过** |
| **启动耗时** | 极快 | 首次编译慢（秒~分钟级，可缓存复用） |
| **动态形状触发重编译** | 无此问题 | 需标记动态维度（`mark_dynamic`），防 Graph Break |

## 4. 合上笔记自测

- [ ] 为什么把 `RMSNorm + Residual Add` 融合成一个 Kernel 能大幅提速？（提示：算量没少，省的是 HBM 读写次数和 Kernel Launch）
- [ ] 什么是 Graph Break（图断裂）？如果在 `forward()` 里混入 Python `if tensor.item() > 0:` 会对 `torch.compile` 造成什么影响？
