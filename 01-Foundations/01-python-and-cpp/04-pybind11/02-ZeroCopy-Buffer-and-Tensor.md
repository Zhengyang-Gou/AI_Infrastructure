---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 04-pybind11
done: false
---

# 02 · Buffer 与 Tensor 零拷贝传递

> **这一篇学完要搞懂：** 把大数组或 GPU Tensor 从 Python 传进 C++ 时，怎么拿到裸指针原地操作，避免隐式深拷贝吃光性能。

## 1. 先看一个具体问题

你在 C++ 里写了一个高性能数组算子，签名写成 `void process(std::vector<float> v)` 并用 `#include <pybind11/stl.h>` 绑定。结果每次从 Python 传一个 100 万元素的数组进去，光**把 Python 对象拷成 `std::vector` 就花了好几毫秒**，比算子本身还慢。

## 2. 它是怎么工作的？

利用 Python Buffer Protocol（`py::buffer` / `py::array_t`）或 PyTorch C++ API（`at::Tensor`），只传递描述符（首地址、Shape、Strides），底层共享同一块物理内存或 GPU 显存：

```text
Python: arr (NumPy / PyTorch Tensor)
           │  仅传元数据描述符（几十字节，零拷贝）
           ▼
C++:   info = arr.request()  /  tensor.data_ptr<float>()
           │  直接按裸指针读写同一块 CPU 内存或 GPU 显存
```

> **易踩坑**：传入切片（如 `arr[::2]` 或转置后的 Tensor）时内存可能是**非连续（Non-contiguous）**的！C++ 按连续指针遍历前，必须检查 `tensor.is_contiguous()`（或在 `py::array_t<float, py::array::c_style>` 中约束 C 连续布局）。

## 3. 容易混的概念对比

| C++ 接收类型 | 是否零拷贝 | 支持 GPU 显存？ | 典型场景 |
| :--- | :--- | :--- | :--- |
| **`std::vector<T>`** | ❌ 发生完整元素拷贝 | ❌ | 几十个整数配置、少量 block_id |
| **`py::array_t<T>` / `py::buffer`** | ✅ 共享指针 | ❌（仅 Host） | CPU 侧大缓冲、自定义数值预处理 |
| **`torch::Tensor` (`at::Tensor`)** | ✅ 直接 `data_ptr<T>()` | ✅ 支持 CUDA | vLLM / DeepEP / SGLang 自定义算子与通信库 |

## 4. 最小代码：NumPy 数组零拷贝原地计算

```cpp
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

void scale_inplace(py::array_t<float, py::array::c_style | py::array::forcecast> arr,
                   float factor) {
    py::buffer_info info = arr.request();
    float* ptr = static_cast<float*>(info.ptr);
    size_t n = static_cast<size_t>(info.size);

    py::gil_scoped_release release;
    for (size_t i = 0; i < n; ++i) ptr[i] *= factor;
}

PYBIND11_MODULE(fast_ops, m) {
    m.def("scale_inplace", &scale_inplace);
}
```

## 5. 合上笔记自测

- [ ] 为什么绑定 `std::vector<float>` 传大数组会很慢？怎么改成零拷贝？
- [ ] 如果 Python 传进来一个转置后的非连续 Tensor，C++ 直接拿 `data_ptr()` 线性遍历会出什么错？
