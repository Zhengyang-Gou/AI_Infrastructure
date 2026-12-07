---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 02-cuda-execution
done: false
---

# 01 · CUDA Stream、Event 与重叠执行

> **这一篇学完要搞懂：** GPU 计算为什么默认是异步的、哪些 PyTorch 操作会偷偷触发 CPU–GPU 隐式同步破坏流水线，以及多 Stream 如何实现计算与拷贝/通信重叠（Overlap）。

## 1. 先看一个具体问题

你在 PyTorch Decode 循环里加了一行调试日志 `if token_id.item() == eos_id:`——结果推理吞吐直接掉了 20%！因为 `.item()` 会把 GPU 标量搬回 CPU，强行触发 **CPU–GPU 同步屏障**，把整个异步流水线打断。

## 2. 它是怎么工作的？

CPU 下发 CUDA Kernel（Launch）时**只是把任务丢进 GPU 命令队列立刻返回**，并不等 GPU 算完：

```text
Stream 0 (计算流):  [Kernel 1] ──▶ [Kernel 2] ──▶ [Kernel 3]
Stream 1 (拷贝/通信流):     [H2D Pinned Copy / NCCL All-Reduce]   <-- 与计算并行 Overlap！
                              ▲
                   Event 细粒度跨流同步 (wait_stream / record_event)
                   避免用重型的 cudaDeviceSynchronize() 卡死所有流！
```

- **同 Stream 严格保序**，**不同 Stream 可并发重叠**（如计算流跑 FFN，通信流跑 All-to-All / KV 传输）。
- **必须警惕的隐式同步点**：`tensor.item()`、`tensor.cpu()`（非异步）、`print(gpu_tensor)`、`torch.nonzero()`（输出 shape 依赖 GPU 数据，必须回 CPU 才知道大小）。

## 3. 容易混的同步方式对比

| 同步方式 | 阻塞谁 | 粒度 | 工程建议 |
| :--- | :--- | :--- | :--- |
| **`torch.cuda.synchronize()`** | 阻塞 CPU 等该卡所有 Stream 清空 | 最粗 | 仅用于 benchmark 计时，热路径禁用 |
| **`event.synchronize()`** | 阻塞 CPU 等单个 Event 完成 | 中 | 必要时回传最终采样结果 |
| **`stream_b.wait_event(event)`** | **不阻塞 CPU**，仅让 GPU 流 B 等流 A 到位 | 最细（推荐） | 计算与通信/H2D 流水线 Overlap |

## 4. 最小代码：双 Stream + Event 细粒度 Overlap

```python
import torch

compute_stream = torch.cuda.Stream()
copy_stream = torch.cuda.Stream()
ev = torch.cuda.Event()

# 在 copy_stream 异步 H2D，完成后打 Event 标记
with torch.cuda.stream(copy_stream):
    gpu_x = cpu_pinned_x.to("cuda", non_blocking=True)
    ev.record(copy_stream)

# compute_stream 在 GPU 侧等 Event，CPU 完全不阻塞
with torch.cuda.stream(compute_stream):
    compute_stream.wait_event(ev)
    out = gpu_x @ weight
```

## 5. 合上笔记自测

- [ ] 为什么在推理热循环里调用 `gpu_tensor.item()` 或 `torch.nonzero(gpu_tensor)` 会破坏 GPU 流水线？
- [ ] `stream_b.wait_event(ev)` 和 `ev.synchronize()` 最大的区别是什么？
