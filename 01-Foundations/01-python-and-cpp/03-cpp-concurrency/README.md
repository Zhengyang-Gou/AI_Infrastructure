# 03 · C++ 并发原语

掌握多线程同步最核心的四块底座：互斥锁、条件变量、原子操作与 CAS、以及内存序。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [互斥锁与防死锁](01-Mutex-and-Deadlock.md) | `mutex`、`lock_guard`/`unique_lock`/`scoped_lock`、`shared_mutex` 选型与死锁预防 |
| 02 | [条件变量与虚假唤醒](02-Condition-Variable.md) | `cv.wait` 谓词防虚假唤醒、先解锁再 `notify`、优雅退出 |
| 03 | [原子操作、CAS 与 ABA 问题](03-Atomic-and-CAS.md) | `std::atomic`、CAS 循环、`weak` vs `strong`、ABA 与版本号解法 |
| 04 | [内存序与指令重排](04-Memory-Order.md) | Store Buffer `(0,0)` 反例、`relaxed` / `acquire-release` / `seq_cst` |

---

[上一专题：02 · 现代 C++ 核心](../02-modern-cpp-core/README.md) · [返回 01 · Python 与 C++ 运行时](../README.md) · [下一专题：04 · pybind11 胶水层](../04-pybind11/README.md)
