# 01 · Python 运行时

理解推理服务控制面为什么采用「异步协程接并发 + 多进程绕开 GIL + ZMQ 控制面 + SharedMemory 大缓冲」的工业架构。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [asyncio 事件循环](01-Asyncio-Event-Loop.md) | 单线程协作式调度、阻塞事件循环对 TTFT 的灾难影响 |
| 02 | [GIL 与多进程解耦](02-GIL-and-Multiprocessing.md) | GIL 限制、vLLM V1 进程拆分、降低 Python CPU 调度开销 |
| 03 | [ZeroMQ 与 msgspec 序列化](03-ZeroMQ-and-Msgspec.md) | ZMQ `ipc://` 控制面、`ROUTER/DEALER`、`msgspec` 替代 `pickle` |
| 04 | [SharedMemory 与 mmap 零拷贝通信](04-SharedMemory-and-Mmap.md) | vLLM V1 `ShmRingBuffer` 多卡广播、`/dev/shm` 同步与权重 `mmap` |

---

[返回 01 · Python 与 C++ 运行时](../README.md) · [下一专题：02 · 现代 C++ 核心](../02-modern-cpp-core/README.md)
