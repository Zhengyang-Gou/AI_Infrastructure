# 02 · 现代 C++ 核心

聚焦 AI Infra 面试高频与工业推理代码（Mooncake / NIXL / TRT-LLM / PyTorch C++）真正用到的 6 个核心机制，跳过偏门模板元编程。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [RAII 与智能指针](01-RAII-and-Smart-Pointers.md) | RAII、`unique_ptr`/`shared_ptr`/`weak_ptr`、控制块与线程安全边界 |
| 02 | [移动语义与零拷贝视图](02-Move-Semantics-and-ZeroCopy.md) | 右值引用、`std::move`、`const T&`/`string_view`、`= delete` 禁拷贝 |
| 03 | [内存对齐与 Cache Line 伪共享](03-Memory-Layout-and-CacheLine.md) | 结构体对齐、64B Cache Line、伪共享与 `alignas(64)` |
| 04 | [虚函数表与多态开销](04-Virtual-Table-and-Polymorphism.md) | `vptr`/`vtable`、虚析构函数防泄漏、热路径多态代价 |
| 05 | [常用 STL 容器布局与坑](05-STL-Containers-and-Pitfalls.md) | `vector` 扩容与迭代器失效、`reserve`/`emplace_back`、`unordered_map`/`list` |
| 06 | [Lambda 捕获与生命周期陷阱](06-Lambda-and-Lifetime.md) | `[&]` 异步悬空引用坑、`shared_ptr` 值捕获保活 |

---

[上一专题：01 · Python 运行时](../01-python-runtime/README.md) · [返回 01 · Python 与 C++ 运行时](../README.md) · [下一专题：03 · C++ 并发原语](../03-cpp-concurrency/README.md)
