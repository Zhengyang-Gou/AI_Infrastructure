---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 06 · Lambda 捕获与生命周期陷阱

> **这一篇学完要搞懂：** C++ Lambda 底层是怎么捕获外部变量的，以及为什么在线程池、异步回调里随手写 `[&]` 是最隐蔽的崩溃元凶。

## 1. 先看一个具体问题

你在请求处理函数里把一个清理/传输任务丢给后台线程池异步执行，顺手写了 `[&]` 引用捕获：

```cpp
void submit_async(ThreadPool& pool) {
    int req_id = 42;
    pool.enqueue([&] {
        // ❌ 灾难！submit_async 早就 return 了，栈上的 req_id 已销毁
        // 后台线程读到的是垃圾内存或直接段错误！
        log_finish(req_id);
    });
}
```

## 2. 它是怎么工作的？

编译器会把每个 Lambda 翻译成一个匿名函数对象（Functor 结构体），**捕获列表里的变量会变成这个结构体的成员变量**：

- **值捕获 `[x]` / `[=]`**：在创建 Lambda 时把 `x` 拷贝（或用广义捕获 `[p = std::move(ptr)]` 移动）进结构体，生命周期随 Lambda 走，**异步安全**。
- **引用捕获 `[&x]` / `[&]`**：结构体里只存了一个指向外部栈变量的引用/裸指针；**只适用于同步立即执行的场景**（如 `std::sort`、`cv.wait(lk, [&]{...})`），严禁逃逸出当前作用域！
- **成员函数里捕获 `[this]`**：同样是裸指针！如果对象在异步任务执行前就被 `delete` 了，回调访问成员变量直接崩溃——正确做法是让类继承 `std::enable_shared_from_this<T>`，用 **`[self = shared_from_this()]`** 按值捕获延长对象寿命。

## 3. 容易混的概念对比

| 捕获写法 | 底层存什么 | 能否用于异步/线程池 | 典型安全场景 |
| :--- | :--- | :--- | :--- |
| **`[&]` / `[&x]`** | 外部变量的引用（裸指针） | ❌ 极易悬空崩溃 | `cv.wait` 谓词、`std::sort` 等同步局部调用 |
| **`[=]` / `[x]`** | 值的独立拷贝 | ✅ 安全（注意不要隐式捕获 `this`） | 异步任务传轻量标量/ID |
| **`[p = std::move(u)]`** | 移动接管 `unique_ptr`/大缓冲 | ✅ 安全且零拷贝 | 把独占资源移交后台线程处理 |
| **`[self = shared_from_this()]`** | 增加对象强引用计数 | ✅ 彻底保活对象 | 异步网络/RDMA 完成回调 |

## 4. 最小代码：异步安全保活与移动捕获

```cpp
#include <functional>
#include <memory>
#include <utility>
#include <vector>

struct TransferTask : std::enable_shared_from_this<TransferTask> {
    int req_id = 7;

    std::function<void()> make_callback(std::vector<int> payload) {
        auto self = shared_from_this();
        // ✅ 显式值捕获 self 保活对象，显式移动捕获 payload 避免拷贝
        return [self = std::move(self), data = std::move(payload)]() {
            int x = self->req_id + static_cast<int>(data.size());
            (void)x;
        };
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么 `cv.wait(lk, [&]{ return !q_.empty(); })` 用 `[&]` 是安全的，而把 `[&]` 丢进异步线程池却是危险的？
- [ ] 在类的成员函数里写 `[=]` 捕获成员变量时，实际上捕获的是成员变量拷贝还是 `this` 裸指针？
- [ ] 如何把一个不可拷贝的 `std::unique_ptr` 移交给 Lambda 并在后台线程安全使用？
