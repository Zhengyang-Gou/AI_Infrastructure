# 03 · IO 多路复用与 epoll

理解高并发在线推理服务（FastAPI / `asyncio` / ZMQ）如何靠 `epoll` 单线程扛住上万条流式长连接。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [select / poll / epoll 机制对比](01-Select-Poll-Epoll.md) | 内核红黑树 + 就绪链表回调，彻底解决 C10K 轮询瓶颈 |
| 02 | [LT vs ET 与非阻塞读写循环](02-LT-vs-ET-and-NonBlocking.md) | 水平触发 vs 边缘触发、为什么 ET 必须配 `O_NONBLOCK` 读到 `EAGAIN` |

---

[上一专题：02 · 虚拟内存、锁页与零拷贝](../02-memory-and-zerocopy/README.md) · [返回 03 · 操作系统与工程环境](../README.md) · [下一专题：04 · Linux 排障与 Docker 速查](../04-linux-and-docker/README.md)
