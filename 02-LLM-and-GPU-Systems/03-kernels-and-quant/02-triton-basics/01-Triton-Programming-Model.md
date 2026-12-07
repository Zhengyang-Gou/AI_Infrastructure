---
module: 02-LLM-and-GPU-Systems
submodule: 03-kernels-and-quant
topic: 02-triton-basics
done: false
---

# 01 · Triton 编程模型与访存抽象

> **这一篇学完要搞懂：** Triton 为什么比手写 CUDA 省 80% 心智负担（Block 级编程），以及 `tl.program_id`、`tl.arange`、Masking 三个最核心原语。

## 1. 先看一个具体问题

手写 CUDA 需要手动操心每个线程 ID、Shared Memory 分配、Bank Conflict Padding、Warp Shuffle 归约——写一个安全高效的 Fused RMSNorm 动辄 150 行。**Triton** 让你只按 **Block（一整行/一整块数据）** 思考，把 Shared Memory 调度、合并访存和指令流水全交给编译器自动生成。

## 2. 它是怎么工作的？

```text
CUDA 视角:   每个实例 = 1 个 Thread  (你管 1 个标量，手动管同步与 SRAM)
Triton 视角: 每个实例 = 1 个 Program (对应 1 个 Thread Block，直接操作一整段向量/矩阵块!)
```

写任何 Triton Kernel 固定只需要 4 步：
1. **定位当前块**：`pid = tl.program_id(axis=0)`（比如每个 Program 负责处理矩阵的第 `pid` 行）。
2. **算出一组指针**：`cols = tl.arange(0, BLOCK_SIZE)`（注意 `BLOCK_SIZE` 必须是 **2 的幂**），`ptrs = row_start + cols`。
3. **带 Mask 批量加载**：`mask = cols < N`（防止最后多余的 2 的幂槽位越界读非法显存），`x = tl.load(ptrs, mask=mask, other=0.0)`。
4. **在 SRAM/寄存器内一口气算完并写回**：`tl.store(out_ptrs, y, mask=mask)`。

## 3. CUDA vs Triton 对比

| 维度 | 原生 CUDA C++ | Triton (Python DSL) |
| :--- | :--- | :--- |
| **编程粒度** | 线程级（标量） | Block 级（向量/小矩阵块） |
| **Shared Memory / 合并访存** | 手动管理 | 编译器自动优化 |
| **最适合场景** | 极致 GEMM / FlashAttention-3 / CUTLASS | **逐元素/归约融合算子（Softmax / RMSNorm / RoPE / 量化反量化）** |

## 4. 合上笔记自测

- [ ] Triton 里为什么要求 `BLOCK_SIZE` 必须是 2 的幂，当实际行宽 `N = 3000` 不是 2 的幂时怎么防止越界访存？
- [ ] Triton 的一个 `Program` 对应 CUDA 执行层级里的哪一级（Thread、Warp 还是 Thread Block）？
