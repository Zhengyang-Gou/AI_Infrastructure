---
module: 03-Kernels-and-Optimization
submodule: 02-triton-basics
topic: 02-triton-basics
done: false
---

# 02 · Fused Softmax 与 RMSNorm 实战思路

> **这一篇学完要搞懂：** 为什么把 Softmax 或 RMSNorm 融合成单个 Triton Kernel 能快 2–4 倍、两者的核心 Triton 实现（含 `other=-float('inf')` 掩码坑与超长行分块思路），以及怎么计算 Memory-Bound 算子的真实有效带宽利用率。

## 1. 先看一个具体问题

PyTorch Eager 模式写一行 RMSNorm（`x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight`）或 Safe Softmax：
- 表面一行 Python，底层实际启动 **4–6 个独立 Kernel**，整张特征矩阵反复在 HBM 里**读和写 4–5 趟**！
- 用 Triton 融合成 **1 个 Kernel** 后：把一整行一次性拉进片上 SRAM/寄存器，归约、缩放、指数/开方全在片上完成，最后只写回 HBM **1 次**！

## 2. 实战一：Triton Fused Safe Softmax（注意 Mask 填 `-inf`！）

假设输入矩阵 `[M, N]` 的每行长度 `N` 能装进单个 `BLOCK_SIZE = triton.next_power_of_2(N)`（如 `N ≤ 65536`），每个 Program 负责一整行：

```python
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(X_ptr, Y_ptr, stride_x, stride_y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # 1. 仅从 HBM 读 1 次！关键坑：越界槽位必须填 -inf，否则影响 max 且 e^0 = 1 会污染分母！
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)

    # 2. 全程在片上寄存器/SRAM 完成 Safe Softmax（自动编译为 Warp Shuffle + SMEM 两级归约）
    x_max = tl.max(x, axis=0)
    numerator = tl.exp(x - x_max)
    denominator = tl.sum(numerator, axis=0)
    y = numerator / denominator

    # 3. 仅向 HBM 写 1 次最终结果
    tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)
```

> **超长行怎么破？（当 `N` 太大、整行塞不进 SRAM 时）**：
> 不能把 `BLOCK_SIZE` 无限放大（会撑爆 SMEM/寄存器），必须切分成固定宽度（如 `BLOCK_SIZE = 4096`），外层 `for start in range(0, N, BLOCK_SIZE)` 分块扫描——用 [00 · Online Softmax](../01-attention-kernels/00-Online-Softmax.md) 动态维护 `(m, l)` 两趟完成（第 1 趟分块求出最终全局 `m, l`，第 2 趟分块算 `exp(x - m) / l` 写回），始终把片上内存锁死在常数大小！

## 3. 实战二：Triton Fused RMSNorm（核心 15 行）

RMSNorm 同样是“每行读 1 遍 → 片上求均方根倒数 → 乘权重写回 1 遍”，注意这里越界槽位必须填 `0.0`（才不会污染平方和 `tl.sum(x * x)`）：

```python
@triton.jit
def rmsnorm_kernel(X_ptr, W_ptr, Y_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # 1. 仅从 HBM 读 1 次 x 和 weight 到片上（升 FP32 防平方和溢出）
    x = tl.load(X_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 2. 全部在片上完成规约与缩放（注意：分母必须是实际列宽 N，不能除以 BLOCK_SIZE！）
    mean_sq = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(mean_sq + eps) * w

    # 3. 仅向 HBM 写 1 次最终结果
    tl.store(Y_ptr + row * stride + cols, y, mask=mask)
```

> **两个高频工程细节**：
> 1. **内部必须 `.to(tl.float32)`**：FP16 下 `x * x` 和 `exp` 极易溢出成 `inf`/`NaN`，片上寄存器升 FP32 算完再转回 BF16/FP16 写回 HBM，几乎零额外带宽开销；
> 2. **进一步融合 Residual Add**：vLLM / FlashInfer 中常把 `Residual Add + RMSNorm` 融进同一个 Kernel（一次读 `x` 和 `residual`，原地更新残差同时产出 Norm 结果），再砍掉一趟 HBM 读写。

## 4. 如何衡量你写的 Kernel 够不够快？（有效带宽公式）

Softmax 和 RMSNorm 都是典型 **Memory Bound** 算子，衡量标准不是 FLOPS 而是 **有效 HBM 带宽（MBU）**：

$$\text{Effective Bandwidth (GB/s)} = \frac{\text{读入字节数} + \text{写出字节数}}{\text{Kernel 耗时 (s)} \times 10^9}$$

- 对于 `[M, N]` 的 BF16 矩阵（忽略极小的权重向量）：理论最少搬运 $2 \times M \times N \times 2\text{ B}$（读 1 遍 + 写 1 遍）。
- 如果测出有效带宽达到显卡硬件 HBM 峰值的 **75%–85%+**（例如 A100 约 1.5+ TB/s，H100 约 2.5+ TB/s），就说明已经逼近硬件物理天花板！

## 5. 合上笔记自测

- [ ] 在 `softmax_kernel` 里，为什么 `tl.load(..., mask=mask, other=...)` 必须填 `-float("inf")` 而不能填 `0.0`？而在 `rmsnorm_kernel` 里又为什么必须填 `0.0`？
- [ ] 为什么在 `rmsnorm_kernel` 里把 `x` 转成 `tl.float32` 做 `tl.sum(x * x)`，且最后要除以 `N` 而不是 `BLOCK_SIZE`？
- [ ] 如果要对词表大小 `N = 152,064` 的 Logits 做 Softmax，单行塞不进 `BLOCK_SIZE` 时怎么改写？

> [!note]- 参考答案
>
> 1. **防止 Padding 槽位污染归约结果**：Softmax 里如果越界填 `0.0`，当整行有效值都是负数时会把 `x_max` 污染成 `0`，而且 $e^{0} = 1$ 会被加进分母 `denominator` 彻底算错；填 `-inf` 则既不影响 `max`，且 $e^{-\infty} = 0$ 对分母零贡献。反之 RMSNorm 做的是平方和累加，越界填 `0.0` 才对 `tl.sum(x * x)` 零贡献。
>
> 2. **防 FP16 溢出 + 保证均值分母精确**：FP16 上限仅 65,504，几千维平方和极易直接爆 `inf`；而越界槽位虽然填了 `0.0`，有效元素个数依然是 `N` 而非向上取 2 的幂后的 `BLOCK_SIZE`，除以 `BLOCK_SIZE` 会把方差算小。
>
> 3. **拆成固定分块循环 + Online Softmax**：按固定 `BLOCK_SIZE`（如 4096）沿行分块循环，第 1 趟用 Online Softmax 递推算出整行的精确 `(m, l)`，第 2 趟再分块读入计算 `exp(x - m) / l` 写回，避免单 Block 吃爆 SRAM 引发 Spilling。

[返回专题目录](README.md) · [上一篇：Triton 编程模型与访存抽象](01-Triton-Programming-Model.md) · [下一专题：03 · 低精度量化](../03-quantization/README.md)
