---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 01-python-runtime
done: false
---

# 04 · SharedMemory 与 mmap 零拷贝通信

> **这一篇学完要搞懂：** 跨进程传递大块数据（例如单机 8 卡 TP 广播批次输入、或加载数十 GB 模型权重）时，为什么连 ZMQ Socket 都太慢，而要靠共享内存（`/dev/shm`）+ 环形缓冲区做到真正零拷贝。

## 1. 先看一个具体问题

单机 8 卡张量并行（TP=8）推理中，每一步 Decode（仅耗时几毫秒），主进程（Rank 0）都要把本步的 `SchedulerOutput` 和输入张量元数据广播给同机的其余 7 个 GPU Worker 进程：
- 如果走 Socket（即使 `ipc://`）：主进程要写 7 遍内核 Socket 缓冲，7 个 Worker 各自再从内核拷回用户态——**8 份拷贝 + 多次系统调用**，Decode 步间气泡立刻变大。
- 如果用 **SharedMemory 环形队列**：主进程写 **1 份**到共享物理内存，7 个 Worker 直接从同一块物理页零拷贝读取！

## 2. 它是怎么工作的？

### 2.1 物理页共享原理（`/dev/shm` + `mmap`）

```text
Rank 0 虚拟地址 ──┐
Rank 1 虚拟地址 ──┼──(各自页表指向同一组物理页帧)──▶ [物理内存 /dev/shm 环形缓冲 RingBuffer]
...               │                                    ├─ Metadata 槽位状态字 (written/read 标志)
Rank 7 虚拟地址 ──┘                                    └─ Data 槽位 (定长零拷贝字节区)
```

- **最容易忽略的问题：共享内存本身不带同步！**
  - 写进程刚写到一半，读进程就去读会拿到脏数据（撕裂读）。
  - 工业界（如 vLLM V1 的 `shm_broadcast.py`）在共享内存头部划出一组 **槽位状态标志位**（每个槽位记录 `written` 及各 Reader 的已读位图）：短等待时自旋（Spin，纳秒级响应），长等待时退让 `sleep/Event` 降 CPU 占用。

### 2.2 文件 `mmap`（模型权重加载利器）

`mmap()` 把磁盘文件（如 `.safetensors`）直接映射到进程虚拟地址空间：
- **不立刻读文件**，访问哪一页才由 OS 缺页加载进内核 Page Cache，直接被用户态指针读取（省掉 `read()` 的内核→用户态拷贝）；
- 多卡多进程同时 `mmap` 只读同一个权重文件时，**所有进程共享同一份物理 Page Cache**，不会把 140GB 权重在宿主机内存里存 8 份导致宿主机 OOM！

## 3. 本仓库源码锚点与 Docker 避坑

- **vLLM V1 工业实现**：见 [repos/vllm/vllm/distributed/device_communicators/shm_broadcast.py](../../../repos/vllm/vllm/distributed/device_communicators/shm_broadcast.py) 的 `ShmRingBuffer` 与 `MessageQueue`（单机多卡广播默认走共享内存，跨机才自动回退 ZMQ TCP）。
- **高频坑（Docker `/dev/shm` 64MB 陷阱）**：Linux 的 `SharedMemory` 底层文件建在 `/dev/shm`（内存文件系统 `tmpfs`）上；Docker 默认只给 64MB，多卡 vLLM / NCCL 必须加 `--ipc=host` 或 `--shm-size=16g`，否则直接触发 `SIGBUS (Bus error)`。

## 4. 最小代码：共享内存零拷贝 + 清理

```python
import numpy as np
from multiprocessing import shared_memory

shm = shared_memory.SharedMemory(create=True, size=1024 * 4)
try:
    writer = np.ndarray((1024,), dtype=np.int32, buffer=shm.buf)
    writer[:4] = [101, 202, 303, 404]

    shm_r = shared_memory.SharedMemory(name=shm.name)
    reader = np.ndarray((1024,), dtype=np.int32, buffer=shm_r.buf)
    print(reader[:4])  # 直接读同一块物理内存，零拷贝
    shm_r.close()
finally:
    shm.close()
    shm.unlink()       # ⚠️ 必须 unlink，否则残留文件永久占着 /dev/shm 内存！
```

## 5. 合上笔记自测

- [ ] 为什么单机 8 卡 TP 广播批次输入时，vLLM V1 优先用 `ShmRingBuffer` 而不是 ZMQ？
- [ ] 如果使用 `SharedMemory` 的进程意外 `kill -9` 崩溃，没执行到 `shm.unlink()`，宿主机 `/dev/shm` 会发生什么？
- [ ] 8 个 Worker 进程同时用 `mmap` 加载同一个 140GB 只读权重文件，宿主机物理内存会被占 140GB 还是 $8 \times 140\text{GB}$？为什么？
