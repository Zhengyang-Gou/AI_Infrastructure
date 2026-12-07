---
module: 01-Foundations
submodule: 03-os-and-env
topic: 02-memory-and-zerocopy
done: false
---

# 02 · Pinned Memory 与异步 DMA

> **这一篇学完要搞懂：** 为什么普通 `malloc` 内存做 GPU 异步拷贝时会退化成慢速同步，以及 Pinned Memory 如何同时支撑 CUDA 异步 H2D 和 RDMA 内存注册。

## 1. 先看一个具体问题

你在 PyTorch 里写了 `tensor.to("cuda", non_blocking=True)`，期待 CPU 立刻继续做下一轮调度，但在 `nsys` 里却发现它依然阻塞了 CPU 且带宽减半——原因是 `tensor` 所在的 CPU 内存是普通 **Pageable（可换页）** 内存，没有 Pin 住！

## 2. 它是怎么工作的？

GPU DMA 引擎和 RDMA 网卡直接按**物理地址**搬运数据，完全不经过 CPU 页表检查。如果 OS 在搬运中途把内存页换出到磁盘或迁移走，DMA 就会写坏别人的内存！

```text
❌ Pageable 内存: [用户内存] ──CPU拷贝──▶ [驱动内部 Pinned Staging] ──DMA──▶ [GPU HBM]
                  (多一次拷贝 + 退化为同步等待 CPU 拷贝完成)

✅ Pinned 内存:   [用户 Pinned 内存] ──────────────DMA 直达────────────────▶ [GPU HBM]
                  (物理页锁定禁止换出，CPU 下发指令后立刻返回，与计算 Overlap)
```

- **工程铁律**：Pinned 内存不可 swap，分配慢且占死物理内存，**绝不能无限制 Pin**。像 vLLM `GPUModelRunner` 会**启动时预分配一小块固定 Pinned Buffer 反复复用**。
- **衔接 RDMA**：RDMA 发送前必须调用 `ibv_reg_mr()` 注册内存区域（Memory Region），底层做的就是**锁页（Pin）+ 把物理页地址表写进网卡硬件**。

## 3. 最小代码：真正实现异步 H2D

```python
import torch

# ✅ pin_memory=True + non_blocking=True 缺一不可
cpu_buf = torch.empty((1024, 1024), dtype=torch.float16, pin_memory=True)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    gpu_buf = cpu_buf.to("cuda", non_blocking=True)  # 真正异步 DMA
```

## 4. 合上笔记自测

- [ ] 为什么普通 Pageable 内存调用 `cudaMemcpyAsync` 时，驱动必须多做一次 CPU 侧 staging 拷贝？
- [ ] 过度使用 Pinned Memory 会给整台服务器带来什么风险？推理引擎怎么规避？
