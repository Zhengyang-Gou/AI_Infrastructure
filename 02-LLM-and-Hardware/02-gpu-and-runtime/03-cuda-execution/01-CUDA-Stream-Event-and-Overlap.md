---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 03-cuda-execution
done: false
---

# 01 · CUDA Stream、Event 与重叠执行

> **这一篇学完要搞懂：** CPU 到底怎么通过命令队列异步驱动 GPU、为什么 Default Stream（Stream 0）和不锁页内存会让你的 Overlap 彻底失效，以及如何用多 Stream + Event 实现计算与拷贝/通信的零阻塞重叠。

## 1. 先看一个具体问题

你在 PyTorch Decode 循环里加了一行调试日志 `if token_id.item() == eos_id:`——结果推理吞吐直接掉了 20%！还有一次你特意开了两条 Stream 做异步 H2D 拷贝（`to("cuda", non_blocking=True)`），打开 `nsys` 一看，**拷贝和计算居然还是完全串行的**——为什么？

答案藏在 **CPU–GPU 异步队列模型**、**Default Stream 同步陷阱** 与 **Pinned Memory 硬件前提** 这三件事里。

## 2. CPU 如何驱动 GPU？（异步命令队列模型）

GPU 是挂在 PCIe 总线上的协处理器，**CPU 和 GPU 之间天然是生产者–消费者关系**：

```text
CPU 侧 (生产者)                           GPU 硬件侧 (消费者)
──────────────────                        ─────────────────────────────────────────
launch(K1) ─┐                             ┌─▶ Stream 0 (计算引擎 / SM 阵列): [K1] ─▶ [K2] ─▶ [K3]
launch(K2) ─┼─▶ Host 命令队列 (微秒返回) ──┤
memcpyAsync─┘                             └─▶ Stream 1 (独立 Copy Engine DMA):   [H2D Pinned Copy]
                                                                                  ▲
                                                     Event 细粒度跨流依赖: stream_compute.wait_event(ev)
                                                     （仅 GPU 内部排队等待，CPU 完全不阻塞！）
```

- **Kernel Launch 是异步的**：CPU 调用 `out = x @ w` 时，只是往 CUDA 驱动的命令缓冲（Pushbuffer）塞一条指令就立刻返回执行下一行 Python，**并不等 GPU 算完**。
- **CUDA Stream（执行流）**：一条逻辑 FIFO 指令队列——
  - **同 Stream 严格保序**（`K2` 必等 `K1` 算完）；
  - **不同 Stream 之间无顺序依赖**，只要硬件资源允许（例如 SM 跑计算、独立 Copy Engine 跑 H2D，或者 SM 跑 GEMM、另一个流跑 NCCL 通信），硬件会自动并行重叠（**Overlap**）。

## 3. 新手最常踩的 3 个隐式同步大坑

| 坑点 | 为什么会悄悄破坏 Overlap？ | 正确写法 |
| :--- | :--- | :--- |
| **1. 隐式 D2H 同步调用** | `tensor.item()`、`tensor.cpu()`（非异步）、`print(gpu_tensor)`、`torch.nonzero()`（输出 shape 依赖 GPU 数据，必须回 CPU 才能分配新张量）都会强制 `cudaStreamSynchronize()` 卡死整条流水线 | 热路径严禁上述调用；结果回传推迟到每步末尾统一批量异步 D2H |
| **2. Legacy Default Stream（Stream 0）陷阱** | CUDA 默认流具有**全卡隐式屏障语义**：任何往 Stream 0 提交的任务都会等其他所有流跑完才开跑，且阻塞其他流直到自己结束！ | 做 Overlap 时，计算流和拷贝/通信流都应显式创建**非默认流**（`torch.cuda.Stream()`） |
| **3. 忘了 `pin_memory=True` 的“假异步”** | `cpu_tensor.to("cuda", non_blocking=True)` 只有在 CPU 内存为**锁页内存（Pinned Memory）**时才真正走 DMA 异步；普通分页内存（Pageable）可能被 OS 换出，驱动被迫先在 CPU 侧同步拷一份到临时锁页缓冲，**静默退化成同步阻塞！** | 对反复 H2D 的输入缓冲（如 vLLM `CpuGpuBuffer`）预先分配 `pin_memory=True` |

## 4. 三种同步方式对比

| 同步方式 | 阻塞谁 | 粒度 | 工程建议 |
| :--- | :--- | :--- | :--- |
| **`torch.cuda.synchronize()`** | 阻塞 CPU 等该卡**所有** Stream 清空 | 最粗 | 仅用于 benchmark 计时，热路径禁用 |
| **`event.synchronize()`** | 阻塞 CPU 等**单个** Event 完成 | 中 | 必要时（如同步调度末步）等待最终采样结果回 CPU |
| **`stream_b.wait_event(event)`** | **不阻塞 CPU**，仅让 GPU 流 B 等流 A 的 Event 到位 | 最细（推荐） | 计算与 H2D / NCCL / KV 传输流水线 Overlap |

## 5. 最小代码：双 Stream + Event + Pinned Memory 真正 Overlap

```python
import torch

# 关键前提：CPU 源缓冲必须锁页（pin_memory=True），否则 non_blocking=True 会退化成同步拷贝！
cpu_pinned_x = torch.randn((4096, 4096), dtype=torch.float16, pin_memory=True)
weight = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)

# 显式建两条非默认流，避开 Stream 0 的全卡隐式屏障
compute_stream = torch.cuda.Stream()
copy_stream = torch.cuda.Stream()
ev = torch.cuda.Event()

# 1. 在 copy_stream 异步发起 H2D，完成后打 Event 标记
with torch.cuda.stream(copy_stream):
    gpu_x = cpu_pinned_x.to("cuda", non_blocking=True)
    ev.record(copy_stream)

# 2. compute_stream 在 GPU 侧等 Event 到位再算，CPU 全程不阻塞
with torch.cuda.stream(compute_stream):
    compute_stream.wait_event(ev)
    out = gpu_x @ weight
    # 注意：告诉 PyTorch 分配器 gpu_x 正在被 compute_stream 使用，防止提前被回收覆写！
    gpu_x.record_stream(compute_stream)
```

## 6. 合上笔记自测

- [ ] 为什么在推理热循环里调用 `gpu_tensor.item()` 或 `torch.nonzero(gpu_tensor)` 会破坏 GPU 流水线？
- [ ] 如果一个普通 CPU Tensor 没设 `pin_memory=True`，调用 `.to("cuda", non_blocking=True)` 能实现真正异步 H2D 吗？为什么？
- [ ] `stream_b.wait_event(ev)` 和 `ev.synchronize()` 最大的区别是什么？为什么要配合 `tensor.record_stream(stream_b)` 使用？

> [!note]- 参考答案
>
> 1. **强行触发 CPU–GPU 同步屏障**：`.item()` 要把 GPU 上的标量读回 Python 控制流，`torch.nonzero()` 输出的张量形状取决于 GPU 上非零元素的个数，CPU 必须停下来等前面所有在途 GPU Kernel 算完并 D2H 返回结果，才能继续下发下一条指令，瞬间在 `nsys` 上拉出一截长 GPU 空泡。
>
> 2. **不能，会静默退化成同步阻塞**：GPU 的硬件 DMA Copy Engine 只能直接访问物理地址固定不变的锁页内存（Pinned Memory）；普通 Pageable 内存随时可能被 OS 换出，CUDA 驱动只能先阻塞 CPU 把数据拷进驱动内部的临时 Pinned 缓冲再启动 DMA，导致拷贝无法与计算真正重叠。
>
> 3. **前者只在 GPU 侧排队等待、不阻塞 CPU，后者会卡死 CPU 线程**：跨流使用时还必须调 `gpu_x.record_stream(compute_stream)`——否则 `copy_stream` 一拷完，PyTorch Caching Allocator 以为 `gpu_x` 没人用了就可能立刻把这块显存分给下一个张量，导致 `compute_stream` 读到被覆写的脏数据。

[返回专题目录](README.md) · [下一篇：CUDA Graph 原理与使用限制](02-CUDA-Graph.md)
