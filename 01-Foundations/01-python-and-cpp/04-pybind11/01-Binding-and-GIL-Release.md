---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 04-pybind11
done: false
---

# 01 · 模块绑定与释放 GIL

> **这一篇学完要搞懂：** Python 调用 C++ 扩展时 GIL 默认是谁拿着的，为什么 C++ 耗时逻辑必须主动释放 GIL，以及释放期间什么绝对不能碰。

## 1. 先看一个具体问题

你用 C++ 写了个 RDMA 等待函数通过 `pybind11` 暴露给 Python。线程 A 调它等待 5ms 传输完成，结果线程 B（做心跳/预处理）也跟着卡死了 5ms：

- 因为进入 `pybind11` 函数时，**当前线程依然死死握着 Python 的 GIL**，不手动释放，其他 Python 线程一步都走不动。

## 2. 它是怎么工作的？

用 RAII 守卫在纯 C++ 逻辑外包一层：

```text
Python 调 C++ 扩展（持有 GIL）
  │
  ├─ 1. 解析 Python 参数，取出纯 C++ 数据/指针
  ├─ 2. py::gil_scoped_release release;   ──▶ 释放 GIL，其他 Python 线程恢复并行
  ├─ 3. 执行纯 C++ 计算 / 阻塞 IO / RDMA / CUDA
  └─ 4. 离开作用域，release 析构自动重新拿回 GIL（异常也不漏）
```

> **生死铁律**：在 `gil_scoped_release` 作用域内，**绝对不能访问、创建或析构任何 `py::object`（包括 `py::list`/`py::str`）**，否则直接引发未定义行为或段错误。相反，若 C++ 自建后台线程要回调 Python 函数，必须先加 `py::gil_scoped_acquire`。

## 3. 容易混的概念对比

| 守卫写法 | 作用时机 | 适用场景 |
| :--- | :--- | :--- |
| **`py::gil_scoped_release`** | 局部作用域内释放 GIL | 函数前段需解析 `py::object`，中段执行纯 C++ 耗时逻辑 |
| **`py::call_guard<py::gil_scoped_release>()`** | 整个 C++ 函数调用期间释放 GIL | 函数参数全为纯 C++ 类型（`int`/`double` 等），一行省事 |
| **`py::gil_scoped_acquire`** | 在无 GIL 的 C++ 线程中临时拿回 GIL | C++ 后台线程回调 Python callback |

## 4. 最小代码：局部释放 GIL

```cpp
#include <pybind11/pybind11.h>
#include <thread>
#include <chrono>
namespace py = pybind11;

int wait_io(int ms) {
    // 若函数参数全是纯 C++ 类型，也可直接在 m.def 里加 call_guard
    {
        py::gil_scoped_release release;
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    } // 自动重新获取 GIL
    return ms;
}

PYBIND11_MODULE(demo_ext, m) {
    m.def("wait_io", &wait_io, "Simulate blocking C++ I/O without holding GIL");
}
```

## 5. 合上笔记自测

- [ ] 为什么在 `py::gil_scoped_release` 作用域内碰 `py::list` 会崩溃？
- [ ] `py::gil_scoped_release` 和 `py::gil_scoped_acquire` 分别在什么线程里用？
