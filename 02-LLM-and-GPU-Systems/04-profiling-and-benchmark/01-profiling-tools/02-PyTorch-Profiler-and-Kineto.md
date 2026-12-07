---
module: 02-LLM-and-GPU-Systems
submodule: 04-profiling-and-benchmark
topic: 01-profiling-tools
done: false
---

# 02 · PyTorch Profiler 与 Chrome Trace

> **这一篇学完要搞懂：** PyTorch Profiler 与 `nsys` 的分工差别，以及怎么在 10 行代码里定位“到底是哪一行 Python 代码或哪个算子吃掉了最多的时间”。

## 1. 先看一个具体问题

你在 `nsys` 上看到 GPU 出现了 3ms 的大片空白气泡，知道是 CPU 调度慢了，但 `nsys` 默认看不到每一行 Python 函数名——此时需要用 **PyTorch Profiler（Kineto）** 把 Python 调用栈、PyTorch 算子和底层 CUDA Kernel 一一对应起来。

## 2. `nsys` vs PyTorch Profiler 分工

| 维度 | Nsight Systems (`nsys`) | PyTorch Profiler (`torch.profiler`) |
| :--- | :--- | :--- |
| **视野层级** | 整机系统级（多进程、OS 线程、CUDA、NCCL、RDMA） | 单进程 PyTorch 级（Python 调用栈 + ATen 算子 + 显存） |
| **运行时开销** | 极低（接近真实生产耗时） | 较高（开 `with_stack=True` 会明显拖慢 CPU） |
| **最佳配合** | 先用 `nsys` 看宏观气泡、多卡同步与通信占比 | 定位到单步 CPU/算子异常后，用 PyTorch Profiler 钻进 Python 代码行 |

## 3. 最小代码：抓 3 步稳态并导出 Perfetto 视图

```python
import torch
from torch.profiler import profile, ProfilerActivity, schedule

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=2, warmup=2, active=3, repeat=1), # 跳过前 4 步冷启动
    record_shapes=True,
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
) as prof:
    for step in range(7):
        run_one_step()
        prof.step()

# 直接按 CUDA 耗时 Top 10 汇总打印
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

导出的 `trace.json` 直接拖进 **`ui.perfetto.dev`**（比老版 `chrome://tracing` 流畅得多，支持几百 MB 大文件）即可缩放查看每条算子从 CPU 发起到 GPU 执行的流向箭头。

## 4. 合上笔记自测

- [ ] 为什么在 PyTorch Profiler 里必须配 `schedule(wait=..., warmup=..., active=...)`？
- [ ] vLLM 线上服务自带 `/start_profile` 和 `/stop_profile` 接口，底层对接的通常是哪个工具？什么时候该换 `nsys`？
