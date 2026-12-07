---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 04 · 虚函数表与多态开销

> **这一篇学完要搞懂：** C++ 运行时多态底层怎么靠 `vptr` / `vtable` 派发、为什么基类析构函数必须加 `virtual`，以及为什么极热循环里要避开虚函数。

## 1. 先看一个具体问题

你在推理引擎里抽象了一个接口基类 `KVConnectorBase`，下面有 `NixlConnector` 和 `MooncakeConnector` 两个子类（子类里各自持有 RDMA 内存缓冲区）。上层通过 `std::unique_ptr<KVConnectorBase>` 管理它：

- 如果基类的析构函数**忘了写 `virtual`**：当指针销毁时，编译器只按静态类型调用 `~KVConnectorBase()`，**子类的析构函数完全不会执行**，RDMA 显存/连接全部泄漏！

## 2. 它是怎么工作的？

只要类里声明了至少一个 `virtual` 函数，编译器就会为该类生成一张全局只读的 **虚函数表（`vtable`）**，并在该类的**每个对象内存头部**塞一个隐藏指针 **`vptr`**（占 8 字节）：

```text
Base* p ──▶ [对象内存: vptr | 成员变量...]
                       │
                       ▼ (运行时查一次表)
          Derived 的 vtable: [ &Derived::~Derived | &Derived::send | ... ]
```

- **动态绑定过程**：调用 `p->send()` 时，CPU 先从对象头读 `vptr`，再根据函数槽位偏移去 `vtable` 拿函数地址，最后间接跳转执行。
- **性能代价**：
  1. 多 1~2 次内存间接寻址；
  2. **编译器无法做内联优化（Inline）**（编译期不知道具体调哪个子类）；
  3. 频繁在多种子类间切换可能触发分支预测失败。
  *结论*：在模块边界（如 `KVConnector`、`QuantMethod`、每步调用一次的接口）用虚函数几乎零感知；但在**每秒执行百万次的内层算子循环**里严禁放虚函数，应改用模板（静态多态）或批量分发。

## 3. 容易混的概念对比

| 特性 | 运行时多态（`virtual`） | 编译期多态（模板 / CRTP） |
| :--- | :--- | :--- |
| **派发时机** | 运行时查 `vtable` | 编译期实例化直接调用 |
| **能否内联** | 通常不能 | ✅ 完全可内联，零调用开销 |
| **适用位置** | 框架扩展点（Connector / Backend / Allocator 接口） | 高频内层循环、通用数据结构与算子 |

## 4. 最小代码：虚析构函数 + `override`

```cpp
#include <memory>

class KVConnectorBase {
public:
    virtual ~KVConnectorBase() = default;      // ⚠️ 基类必须虚析构！
    virtual void send(const void* buf, size_t bytes) = 0;
};

class NixlConnector final : public KVConnectorBase {
public:
    ~NixlConnector() override { /* 释放 RDMA MR 等子类资源 */ }
    void send(const void* buf, size_t bytes) override { /* ... */ }
};

void run() {
    std::unique_ptr<KVConnectorBase> conn = std::make_unique<NixlConnector>();
    // 离开作用域时会通过 vtable 正确先调 ~NixlConnector()，再调 ~KVConnectorBase()
}
```

## 5. 合上笔记自测

- [ ] 如果一个空类加上一个 `virtual` 函数，`sizeof` 会从 1 字节变成多少字节（64 位机器）？为什么？
- [ ] 为什么基类指针指向子类对象时，基类析构函数不加 `virtual` 会导致内存泄漏？
- [ ] 为什么 `constructor`（构造函数）不能是虚函数？
