# 01 · Python 与 C++ 运行时

聚焦推理引擎控制面与性能热路径里真实用到的语言运行时机制，按专题拆分子目录。

## 目录索引

| 子目录 | 核心聚焦 | 篇数 |
| :--- | :--- | :--- |
| [01 · Python 运行时](01-python-runtime/README.md) | `asyncio` 事件循环、GIL 与多进程、ZMQ/`msgspec`、SharedMemory/`mmap` | 4 篇 |
| [02 · 现代 C++ 核心](02-modern-cpp-core/README.md) | RAII/智能指针、移动语义/零拷贝、内存对齐、虚函数表、STL 容器坑、Lambda 生命周期 | 6 篇 |
| [03 · C++ 并发原语](03-cpp-concurrency/README.md) | 互斥锁与防死锁、条件变量与虚假唤醒、原子/CAS/ABA、内存序与指令重排 | 4 篇 |
| [04 · pybind11 胶水层](04-pybind11/README.md) | 跨语言绑定与释放 GIL、Buffer/Tensor 零拷贝传递 | 2 篇 |
| [05 · nanobind 与 Rust](05-nanobind-and-rust/README.md) | 选修：`nanobind` 轻量绑定与 Rust 在推理路由中的应用 | 待补充（占位） |

---

[返回 01 · Foundations](../README.md) · [下一节：02 · Infra 高频手撕](../02-infra-coding/README.md)
