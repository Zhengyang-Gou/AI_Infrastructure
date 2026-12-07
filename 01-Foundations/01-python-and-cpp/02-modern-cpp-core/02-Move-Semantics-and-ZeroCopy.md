---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 02 · 移动语义与零拷贝视图

> **这一篇学完要搞懂：** `std::move` 如何用 O(1) 指针交接代替深拷贝、`string_view` 怎么省掉字符串拷贝，以及为什么资源管理类必须用 `= delete` 禁拷贝。

## 1. 先看一个具体问题

你拼好了一个包含 10 万个 token ID 的 `std::vector<int>`，准备塞进请求队列；如果直接按值传递 `q.push(tokens)`，会触发深拷贝（`malloc + memcpy`）。而如果你写了一个封装 `cudaStream_t` 的类却没禁拷贝，不小心按值传参会导致两份对象析构时**重复销毁同一个句柄（Double Free）**。

## 2. 它是怎么工作的？

### 2.1 左值 vs 右值与移动构造

- **左值（lvalue）**：有名字、有持久地址的对象，默认走**拷贝构造**。
- **右值（rvalue）**：临时对象或被 `std::move(x)` 强转成 `T&&` 的对象，优先走**移动构造**：

```text
拷贝构造:  dst ──▶ 新 malloc 100MB ──▶ memcpy(src -> dst)   [O(N) 慢]
移动构造:  dst.ptr = src.ptr; src.ptr = nullptr;            [O(1) 偷指针]
```

> **注意**：`std::move(x)` 自身**不产生任何拷贝或移动指令**，它只是一个编译期类型转换（`static_cast<T&&>`），告诉后续函数“可以放心偷走 `x` 的资源”。

### 2.2 只读零拷贝视图与禁用拷贝

- **只读传参**：大对象一律传 `const T&`；只读字符串切片用 C++17 **`std::string_view`**（本质就是一个 `{const char* ptr, size_t len}`，绝不分配堆内存，注意不要指向已销毁的临时 string）。
- **Rule of Zero / Five**：不直接管裸资源的类什么都不写（全靠智能指针/vector 自动生成）；一旦自己管了裸句柄（FD/锁/显存），直接 `= delete` 禁拷贝构造和拷贝赋值，只保留移动语义。

## 3. 容易混的概念对比

| 传参 / 语义 | 是否发生堆分配 | 适用场景 |
| :--- | :--- | :--- |
| **`T x`（按值传参）** | 发生拷贝（除非传入右值触发移动） | `int`、指针等极小标量 |
| **`const T& x`** | 零拷贝 | 只读访问 `vector`、结构体等大对象 |
| **`std::string_view`** | 零拷贝（支持 C 字符串与子串切片） | 只读解析路由路径、请求 ID、Header |
| **`std::move(x)`** | 零拷贝（转移所有权，原对象不再使用） | 局部变量交接进队列、转移 `unique_ptr` |

## 4. 最小代码：移动交接 + `= delete` 禁拷贝

```cpp
#include <string_view>
#include <utility>
#include <vector>

class StreamHandle {
    int fd_ = -1;
public:
    explicit StreamHandle(int fd) : fd_(fd) {}
    ~StreamHandle() { /* close(fd_) if fd_ >= 0 */ }

    StreamHandle(const StreamHandle&) = delete;            // 禁拷贝，防 Double Close
    StreamHandle& operator=(const StreamHandle&) = delete;

    StreamHandle(StreamHandle&& other) noexcept : fd_(other.fd_) {
        other.fd_ = -1;                                    // 掏空源对象
    }
};

size_t count_prefix(std::string_view sv) { return sv.size(); } // 不拷贝字符串
```

## 5. 合上笔记自测

- [ ] `std::move` 在运行时到底执行了什么操作？对 `const` 对象调用 `std::move` 会触发移动还是退化成拷贝？
- [ ] `std::string_view` 为什么比 `const std::string&` 更省开销，它最大的生命周期风险是什么？
- [ ] 为什么封装了裸指针或系统句柄的类如果不写拷贝控制，默认浅拷贝会出什么事故？
