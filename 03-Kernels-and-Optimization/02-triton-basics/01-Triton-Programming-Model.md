---
module: 03-Kernels-and-Optimization
submodule: 02-triton-basics
topic: 02-triton-basics
done: false
---

# 01 · Triton 编程模型与访存抽象

> **这一篇学完要搞懂：** Triton 如何把 Python 代码编译为 GPU PTX 机器码、Block 级编程与 1D/2D 指针算术怎么写，以及四大调优参数（`BLOCK_SIZE`、`num_warps`、`num_stages`、`@triton.autotune`）如何一一映射到前面学过的 GPU 硬件机制。

## 1. 先看一个具体问题

手写 CUDA 需要手动操心每个线程 ID、Shared Memory 分配、Bank Conflict Swizzle、Warp Shuffle 归约与 `cp.async` 流水线——写一个安全高效的 Fused RMSNorm 动辄 150 行。**Triton** 让你只按 **Block（一整行或一整块 2D Tile）** 思考，把线程映射、合并访存、Swizzle 和异步流水线全部交给编译器自动生成。

## 2. 编译链路与 Block 级执行模型

```text
@triton.jit Python 函数
   ──▶ 1. Python AST 追踪 ──▶ Triton-IR (TTIR，与硬件无关的 Block 级中间表示)
   ──▶ 2. GPU 布局优化    ──▶ Triton-GPU-IR (TTGIR：自动插入合并访存、Swizzle、cp.async/TMA 与 Warp 归约)
   ──▶ 3. LLVM 后端      ──▶ PTX ──▶ CUBIN (GPU 真实机器码，缓存复用)
```

```text
CUDA 视角:   1 个实例 = 1 个 Thread  (你管 1 个标量，手动管 Shared Memory 与 __syncthreads)
Triton 视角: 1 个实例 = 1 个 Program (对应 1 个 Thread Block，直接对整段向量/矩阵块做批量操作!)
```

### 2.1 1D 与 2D 块指针算术（核心语法 4 步）

写任何 Triton Kernel 都遵循固定四步：**定位 Program → 算指针网格 → 带 Mask 批量加载 → 片上计算并写回**。

- **1D 行向量指针**（如 Softmax / RMSNorm，每个 Program 处理第 `row` 行）：
  ```python
  row = tl.program_id(axis=0)
  cols = tl.arange(0, BLOCK_SIZE)           # BLOCK_SIZE 必须是 2 的幂！
  mask = cols < N                           # 防止尾部超出 N 越界访存
  x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0)
  ```
- **2D 矩阵 Tile 指针**（如 GEMM / Attention，利用 NumPy 风格广播算 2D 地址网格）：
  ```python
  pid_m, pid_n = tl.program_id(0), tl.program_id(1)
  offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 形状 [BLOCK_M]
  offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # 形状 [BLOCK_N]
  # 广播成 [BLOCK_M, BLOCK_N] 的 2D 指针矩阵，支持任意非连续 stride！
  ptrs = A_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an
  mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
  tile = tl.load(ptrs, mask=mask, other=0.0)
  ```

## 3. 四大调优旋钮与 GPU 硬件一一映射

前面在 [01 · GPU 硬件架构](../../02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/README.md) 学的硬件知识，到了 Triton 里全部浓缩为这 4 个调优旋钮：

| Triton 旋钮 | 底层硬件含义 | 调大/调小的权衡 |
| :--- | :--- | :--- |
| **`BLOCK_SIZE` / `BLOCK_M, N, K`** | 单个 Program 一次装进 SRAM/寄存器的分块大小（必须为 2 的幂） | 太小→片上复用差、Kernel 块太多；太大→吃光寄存器/SMEM 导致 Spilling 或 Wave 尾效应 |
| **`num_warps`**（默认 4） | 每个 Program（Block）分配几个 Warp（`4` = 128 线程） | 至少取 `4` 喂满单 SM 的 4 个 Warp Scheduler；归约大行时可增至 `8` |
| **`num_stages`**（默认 2–4） | `cp.async` / TMA 的 SMEM 多级环形缓冲深度（软件流水线） | 增大能更好隐藏 HBM 延迟，但 SMEM 占用成倍涨、可能压低 Occupancy |
| **`@triton.autotune`** | 声明多组 `(BLOCK_SIZE, num_warps, num_stages)` 候选配置 | 首次按 `key`（如 `N`）自动跑真机 Benchmark 选最快配置并缓存 |

## 4. CUDA vs Triton 对比

| 维度 | 原生 CUDA C++ / CUTLASS | Triton (Python DSL) |
| :--- | :--- | :--- |
| **编程粒度** | 线程级（标量 / 手动 Fragment） | Block 级（向量/小矩阵块） |
| **Shared Memory / Swizzle / 流水线** | 手动管理 | TTGIR 编译器自动生成 |
| **最适合场景** | 极致 GEMM / FlashAttention-3 / TMA Warp Specialization | **逐元素/归约融合算子（Softmax / RMSNorm / RoPE / 量化反量化 / Fused MoE）** |

## 5. 合上笔记自测

- [ ] Triton 的 1 个 `Program` 对应 CUDA 执行层级里的哪一级？为什么 `BLOCK_SIZE` 要求是 2 的幂？
- [ ] 在 2D Tile 加载中，`offs_m[:, None] * stride_am + offs_n[None, :] * stride_an` 是如何算出一整块矩阵的显存地址的？
- [ ] 调优 Triton Kernel 时，`num_warps` 和 `num_stages` 分别对应 GPU 硬件里的什么资源？

> [!note]- 参考答案
>
> 1. **对应 1 个 Thread Block（CTA）**：要求 `BLOCK_SIZE` 为 2 的幂是为了让编译器在底层做地址移位、向量化合并访存（`LDG.128`）、Swizzle 和蝶形 Warp Shuffle 归约时无需昂贵除法/取模，边界靠 `mask = cols < N` 兜底。
>
> 2. **利用广播拼出 `[BLOCK_M, BLOCK_N]` 二维偏移矩阵**：`offs_m[:, None]` 形状 `[BLOCK_M, 1]` 乘行步长 `stride_am`，加上 `[1, BLOCK_N]` 形状的列偏移 `offs_n[None, :] * stride_an`，精准定位任意行/列主序（甚至切片非连续）子矩阵的每个元素地址。
>
> 3. **`num_warps` 决定单 Block 分配的 Warp 数（对应 SM 的 4 个 Warp Scheduler 与寄存器切分）；`num_stages` 决定 `cp.async`/TMA 软件流水线在 SMEM 里开的环形缓冲区级数**，过大都会挤占寄存器/SMEM 导致 Occupancy 下降或溢出。

[返回专题目录](README.md) · [下一篇：Fused Softmax 与 RMSNorm 实战思路](02-Fused-Softmax-and-RMSNorm.md)
