---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 01 · RAII 与智能指针

> **这一篇学完要搞懂：** 怎么靠 RAII 彻底杜绝内存/锁/显存句柄泄漏，以及 `unique_ptr`、`shared_ptr`、`weak_ptr` 的开销与线程安全边界。

## 1. 先看一个具体问题

你在 C++ 函数里手动 `malloc` 了一块通信缓冲或打开了一个文件描述符，中间加了几个 `if (err) return -1;`——只要有一条分支忘了 `free`，服务跑几小时就会 OOM 或 FD 耗尽。

## 2. 它是怎么工作的？

**RAII（资源获取即初始化）**：把资源放进对象的构造函数里申请，放进析构函数里释放。离开作用域时编译器保证自动调析构（即使抛异常也不漏）。

智能指针就是专门管理堆内存的 RAII 包装：

```text
unique_ptr: 独占指针，大小 == 裸指针（零额外开销），不可拷贝，只能 std::move

shared_ptr A ──┐        ┌── Control Block (use_count=2, weak_count=1)
               ├──▶ [对象]
shared_ptr B ──┘        ▲
weak_ptr   C ───────────┘  (不加 use_count，防循环引用；访问前调 .lock())
```

> **高频坑**：`shared_ptr` 只有**控制块里的引用计数增减是原子的（线程安全）**；多个线程并发修改**同一个 `shared_ptr` 变量本身**或并发读写**指向的底层对象**都不是线程安全的！

## 3. 容易混的概念对比

| 指针类型 | 所有权 | 额外开销 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **`unique_ptr`** | 独占 | 零（首选） | Worker 独占缓冲、工厂返回值 |
| **`shared_ptr`** | 共享计数 | 控制块内存 + 原子增减计数 | 异步回调共享状态、多处引用的元数据 |
| **`weak_ptr`** | 弱观察 | `.lock()` 原子尝试升级 | 缓存观察者、打破父子双向循环引用 |

## 4. 最小代码：`make_unique` / `make_shared` 与 `weak_ptr`

```cpp
#include <memory>
#include <utility>

struct Buffer { int id; };

void demo() {
    auto u1 = std::make_unique<Buffer>(Buffer{1});
    auto u2 = std::move(u1);                 // u1 变空，所有权 O(1) 转移给 u2

    auto s1 = std::make_shared<Buffer>(Buffer{2}); // 一次分配同时建对象+控制块
    std::weak_ptr<Buffer> w = s1;
    if (auto locked = w.lock()) {            // 安全检查对象是否仍存活
        int x = locked->id; (void)x;
    }
}
```

## 5. 合上笔记自测

- [ ] 为什么推荐优先用 `std::make_shared` 而不是 `std::shared_ptr<T>(new T)`？（提示：内存分配次数与局部性）
- [ ] `shared_ptr` 的哪部分是线程安全的，哪部分不是？
- [ ] 两个对象互相持有对方的 `shared_ptr` 会发生什么？怎么解决？
