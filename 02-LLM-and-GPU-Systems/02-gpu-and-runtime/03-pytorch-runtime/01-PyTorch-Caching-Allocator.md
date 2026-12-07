---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 03-pytorch-runtime
done: false
---

# 01 · PyTorch Caching Allocator 与显存碎片

> **这一篇学完要搞懂：** 为什么 `del tensor` 后 `nvidia-smi` 显示显存丝毫没降、`allocated` 和 `reserved` 的区别，以及 vLLM 为什么要靠 `profile_run` 一次性吃下剩余显存建 KV 池。

## 1. 先看一个具体问题

你明明算出来卡上还有 15GB 空闲显存，申请一个 4GB Tensor 却报了 `CUDA out of memory (reserved 76GB, allocated 62GB)`——多出来的 14GB 既没被你用，也没还给操作系统，卡在了 **PyTorch Caching Allocator 的显存碎片** 里！

## 2. 它是怎么工作的？

直接调底层 `cudaMalloc / cudaFree` 极慢且会隐式同步 GPU，所以 PyTorch 自己包了一层 **缓存显存分配器（Caching Allocator）**：

```text
GPU 物理显存 ──cudaMalloc(大块)──▶ [PyTorch Caching Allocator 池 (reserved)]
                                      ├─ 正在被 Tensor 使用 (allocated)
                                      └─ 已 del 释放但暂不还给 CUDA 驱动 (cached / 碎片空洞)
```

- **`allocated`**：当前存活 Tensor 实际占用的字节数。
- **`reserved`**：PyTorch 从 CUDA 驱动手里要过来并攥在池子里的总量（`nvidia-smi` 看到的是 `reserved` + CUDA 上下文）。调用 `torch.cuda.empty_cache()` 才会把完全空闲的大段归还驱动，但治标不治本。
- **为什么推理引擎启动要做 `profile_run`？**
  1. 加载完模型权重后，用最大预算 Token 数空跑一次前向，测出**激活值峰值显存**；
  2. 算出 `剩余可用显存 = 总显存 * gpu_memory_utilization - 权重 - 峰值激活`；
  3. **一次性向 PyTorch 申请整块固定 KV Cache 物理显存池**，运行时只做逻辑 `BlockTable` 索引切换，彻底杜绝动态分配碎片和中途 OOM！

## 3. 容易混的指标对比

| 指标 / 工具 | 测的是什么 | 常见误解 |
| :--- | :--- | :--- |
| **`torch.cuda.memory_allocated()`** | 当前存活 Tensor 实占显存 | 不包含缓存池空洞和 CUDA 上下文 |
| **`torch.cuda.memory_reserved()`** | PyTorch 缓存池向驱动申请的总量 | `del x` 后不会立刻下降（留在池里复用） |
| **`nvidia-smi`** | 进程占用的全部显存（含 CUDA Context + `reserved`） | 看到占满 90% 不代表显存泄漏，vLLM 默认预占就是 90% |

## 4. 合上笔记自测

- [ ] 为什么在 PyTorch 里 `del tensor` 之后，`nvidia-smi` 的显存数字往往不变？
- [ ] `reserved` 远大于 `allocated` 却依然报 OOM，通常是什么原因造成的？（提示：外部碎片，缺少足够大的连续块）
- [ ] vLLM 在初始化 KV Cache 前做一次 dummy `profile_run` 的目的是什么？
