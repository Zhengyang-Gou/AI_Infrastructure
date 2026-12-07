---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 03-cpp-concurrency
done: false
---

# 01 · 互斥锁与防死锁

> **这一篇学完要搞懂：** 各种 C++ RAII 锁怎么选、读写锁什么时候该用，以及多线程同时拿多把锁时怎么彻底杜绝死锁。

## 1. 先看一个具体问题

线程 A 先锁 `block_pool_mu` 再锁 `request_mu`，线程 B 刚好反过来先锁 `request_mu` 再锁 `block_pool_mu`——两个线程互相握着对方要的锁永久卡死（死锁）。或者临界区里抛了异常，手动写的 `mu.unlock()` 没执行到，整台服务永久卡死。

## 2. 它是怎么工作的？

- **永远不要手写 `mu.lock()/unlock()`**，一律用 RAII 锁包装：
  - `std::lock_guard`：作用域内全程上锁，最轻量。
  - `std::unique_lock`：可手动提前 `unlock()`、可转移所有权、可配合 `condition_variable`。
  - `std::scoped_lock(m1, m2)`（C++17）：同时锁多把锁，内部内置免死锁顺序算法，彻底消灭 AB-BA 死锁。
- **降低锁竞争的 3 个工程招**：缩小临界区（别把 IO/耗时计算放进锁里）、读多写少用 `shared_mutex`、热路径按 Key Hash **分片加锁（Sharded Lock）**。

## 3. 容易混的概念对比

| 锁类型 | 灵活性 | 开销 | 典型场景 |
| :--- | :--- | :--- | :--- |
| **`lock_guard`** | 不可提前解锁 | 最低 | 90% 简单临界区保护 |
| **`unique_lock`** | 可提前解锁、可配合 `cv` | 极低（多 1 个 bool 标志） | `condition_variable`、需先解锁再通知 |
| **`scoped_lock`** | 一次安全锁多把锁 | 低 | 跨两个数据结构原子转移元素 |
| **`shared_mutex`** | 多读单写（`shared_lock` / `unique_lock`） | 比 `mutex` 略重 | 读极多写极少的路由表、配置表 |

## 4. 最小代码：用 `scoped_lock` 杜绝双锁死锁

```cpp
#include <mutex>

struct Account { std::mutex mu; int tokens; };

void transfer(Account& from, Account& to, int n) {
    if (&from == &to) return;
    std::scoped_lock lk(from.mu, to.mu); // C++17 自动避免 AB-BA 死锁
    from.tokens -= n;
    to.tokens += n;
}
```

## 5. 合上笔记自测

- [ ] 死锁产生的 4 个必要条件是什么？工程里打破死锁最常用的两个办法是什么？
- [ ] 为什么在读写都很频繁的场景里，`shared_mutex`（读写锁）反而可能比普通 `mutex` 更慢？
