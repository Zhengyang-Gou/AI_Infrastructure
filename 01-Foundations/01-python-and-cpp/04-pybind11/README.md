# 04 · pybind11 胶水层

掌握 Python 调用 C++/CUDA 扩展模块时的两大工程核心：**释放 GIL** 与 **零拷贝数据传递**。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [模块绑定与释放 GIL](01-Binding-and-GIL-Release.md) | `PYBIND11_MODULE`、`py::gil_scoped_release` / `acquire` 与防段错误铁律 |
| 02 | [Buffer 与 Tensor 零拷贝传递](02-ZeroCopy-Buffer-and-Tensor.md) | `py::array_t` / `py::buffer` 与 `torch::Tensor.data_ptr()` 零拷贝路径 |

---

[上一专题：03 · C++ 并发原语](../03-cpp-concurrency/README.md) · [返回 01 · Python 与 C++ 运行时](../README.md) · [下一专题：05 · nanobind 与 Rust](../05-nanobind-and-rust/README.md)
