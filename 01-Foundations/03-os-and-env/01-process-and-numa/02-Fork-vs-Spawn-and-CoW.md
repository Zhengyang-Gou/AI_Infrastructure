---
module: 01-Foundations
submodule: 03-os-and-env
topic: 01-process-and-numa
done: false
---

# 02 · CoW 与 fork / spawn

> **这一篇学完要搞懂：** Linux `fork()` 为什么很快（写时复制 CoW），以及为什么在 PyTorch / vLLM 多卡 GPU 程序里初始化 CUDA 后严禁 `fork`、必须改用 `spawn`。

## 1. 先看一个具体问题

主进程先调了一次 `torch.cuda.is_available()` 初始化了 CUDA，接着用 Python 默认的 `fork` 启动 8 个多卡 Worker 子进程——瞬间报 **`Cannot re-initialize CUDA in forked subprocess`** 崩溃。

## 2. 它是怎么工作的？

- **`fork()` + 写时复制（Copy-on-Write, CoW）**：`fork()` 不立刻拷贝父进程内存，只复制页表并把物理页标为**只读**；父子共享物理内存，直到某一方写入时触发缺页中断才复制那一页。
- **为什么 CUDA 禁用 `fork()`？**
  1. CUDA 驱动在进程内维护了隐藏的后台线程、锁和 GPU 上下文句柄；
  2. POSIX 规定 `fork()` **只复制当前调用线程，其余后台线程全部消失**；
  3. 如果当时某个后台线程正拿着驱动锁，子进程里这把锁将永远无人释放，且 CUDA 上下文处于半损坏状态。
- **`spawn`**：启动全新干净的进程重新 `import` 并独立初始化自己的 CUDA 上下文（vLLM V1 默认强制 `VLLM_WORKER_MULTIPROC_METHOD=spawn`）。

## 3. `fork` vs `spawn` 对比

| 启动方式 | 内存共享机制 | 启动速度 | 能否在初始化 CUDA 后使用 |
| :--- | :--- | :--- | :--- |
| **`fork`** | CoW 复用父进程内存页 | 极快（毫秒级） | ❌ 禁止（CUDA 上下文损坏/死锁） |
| **`spawn`** | 全新进程从头加载 | 较慢（秒级） | ✅ 多卡 GPU 程序唯一安全选择 |

## 4. 最小代码：安全指定 `spawn`

```python
import multiprocessing as mp

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # 必须在任何 torch.cuda 调用前设置
```

## 5. 合上笔记自测

- [ ] `fork()` 之后的写时复制（CoW）是在哪一刻真正分配新物理内存的？
- [ ] 为什么多线程程序或初始化了 CUDA 的进程调用 `fork()` 极易死锁或崩溃？
