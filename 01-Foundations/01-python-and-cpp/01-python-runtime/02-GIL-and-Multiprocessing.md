---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 01-python-runtime
done: false
---

# 02 · GIL 与多进程解耦

> **这一篇学完要搞懂：** 为什么 Python 多线程无法并行跑 CPU 计算，以及 vLLM V1 怎么通过多进程拆分与对象复用压低 CPU 调度开销。

## 1. 先看一个具体问题

你在单个 Python 进程里开了 4 个线程：1 个接 HTTP + 分词、1 个跑 Scheduler、1 个调 GPU Worker、1 个做 Detokenize。结果 GPU 经常空等，CPU 利用率却死死卡在 100%（单核）：

- 因为 CPython 的 **GIL（全局解释器锁）** 保证同一时刻只有 1 个线程能执行 Python 字节码。API 分词抢占 GIL 时，Scheduler 和 GPU 下发就被卡住，导致 Decode 出现 **CPU Launch Bound**。

## 2. 它是怎么工作的？

把互相干扰的重任务拆进**独立进程**（每个进程拥有独立的解释器和 GIL）：

```text
[API Server 进程]             [EngineCore 进程]              [GPU Worker 进程]
 HTTP / SSE / Tokenize   ──▶   Scheduler / KV Block 管理  ──▶   CUDA Kernel 下发
 (独立 GIL)                    (独立 GIL，专心拼 Batch)         (独立 GIL，贴近 GPU)
```

除了拆进程，降低 Python CPU 调度开销的 3 个高频手段：
1. **复用持久缓冲（Persistent Batch）**：不在每步 Decode 重建几千个 Python 对象和 Tensor，只做增量更新（如 vLLM V1 `InputBatch`）。
2. **异步调度（Async Scheduling）**：CPU 在 GPU 算第 $t$ 步的同时提前准备第 $t+1$ 步的输入，隐藏 Python 调度耗时。
3. **热路径下沉 C++/CUDA Graph**：把高频循环放进 C++ 或捕获成 CUDA Graph 一次性重放。

## 3. 容易混的概念对比

| 并发手段 | 能否利用多核跑 Python | 内存隔离 | 推理引擎典型用途 |
| :--- | :--- | :--- | :--- |
| **`threading`** | ❌ 受 GIL 限制 | 共享内存 | 轻量后台监控、调释放了 GIL 的 C++ 阻塞接口 |
| **`multiprocessing`** | ✅ 各进程独立 GIL | 独立（跨进程需 IPC） | API / EngineCore / 多卡 Worker 彻底解耦 |

## 4. 最小代码：多卡环境安全启动子进程

```python
import multiprocessing as mp

def worker_main(rank: int):
    print(f"Worker {rank} running with independent GIL")

if __name__ == "__main__":
    # 涉及 CUDA 时必须用 spawn，绝不能用默认 fork
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=worker_main, args=(0,))
    p.start()
    p.join()
```

## 5. 合上笔记自测

- [ ] 为什么单进程多线程架构在 Decode 阶段很容易出现 GPU 空闲等待 CPU（CPU Launch Bound）？
- [ ] vLLM V1 把 API Server 和 EngineCore 拆成两个进程的核心收益是什么？
