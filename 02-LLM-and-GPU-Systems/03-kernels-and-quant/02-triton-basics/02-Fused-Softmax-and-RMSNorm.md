---
module: 02-LLM-and-GPU-Systems
submodule: 03-kernels-and-quant
topic: 02-triton-basics
done: false
---

# 02 · Fused Softmax 与 RMSNorm 实战思路

> **这一篇学完要搞懂：** 为什么把 Softmax 或 RMSNorm 融合成单个 Triton Kernel 能快 2~4 倍，以及怎么算出一个 Memory-Bound 算子的真实有效带宽利用率。

## 1. 先看一个具体问题

PyTorch 原生写一行 `x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight`（RMSNorm）：
- 表面一行 Python，底层实际启动了 **5~6 个独立 Kernel**，整张特征矩阵反复在 HBM 里**读和写 4~5 趟**！
- 用 Triton 融合成 1 个 Kernel 后：把一整行一次拉进 SRAM，平方、求和、开方、乘权重全部在片上完成，最后只写回 HBM **1 次**！

## 2. 最小可参考代码：Triton Fused RMSNorm（核心 18 行）

```python
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(X_ptr, W_ptr, Y_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # 1. 仅从 HBM 读 1 次 x 和 weight 到片上
    x = tl.load(X_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 2. 全部在片上 SRAM/寄存器完成规约与缩放（零中间 HBM 写回）
    mean_sq = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(mean_sq + eps) * w

    # 3. 仅向 HBM 写 1 次最终结果
    tl.store(Y_ptr + row * stride + cols, y, mask=mask)
```

> **精度细节**：归约求平方和 / Softmax `exp` 求和时，输入虽然是 FP16/BF16，内部累加必须 `.to(tl.float32)` 防溢出和精度损失，写回时再转回 FP16/BF16。

## 3. 如何衡量你写的 Kernel 够不够快？（有效带宽公式）

Softmax 和 RMSNorm 都是典型 **Memory Bound** 算子，衡量标准不是 FLOPS 而是 **有效 HBM 带宽**：

$$\text{Effective Bandwidth (GB/s)} = \frac{\text{读入字节数} + \text{写出字节数}}{\text{Kernel 耗时 (s)} \times 10^9}$$

- 对于 `[M, N]` 的 BF16 矩阵（忽略极小的权重向量）：理论最少搬运 $2 \times M \times N \times 2\text{ B}$（读 1 遍 + 写 1 遍）。
- 如果测出带宽达到显卡硬件 HBM 峰值的 **75%~85%+**（例如 A100 约 1.5+ TB/s，H100 约 2.5+ TB/s），就说明已经接近硬件物理极限！

## 4. 合上笔记自测

- [ ] 为什么在 `rmsnorm_kernel` 里把 `x` 转成 `tl.float32` 做 `tl.sum(x * x)`，而不直接用 `fp16` 累加？
- [ ] PyTorch 原生实现和你的 Triton Fused 实现的数学计算量（FLOPs）几乎一样，为什么 Triton 版本反而快了数倍？
