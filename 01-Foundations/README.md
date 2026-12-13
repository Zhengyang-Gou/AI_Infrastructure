# 01 · Foundations（计算机底层底座）

本模块作为整个仓库的计算机底层底座，聚焦**直接影响大模型推理延迟、内存拷贝、并发安全与进程间通信的底层运行时机制**，不抠语言冷门语法。所有专题均按原子主题拆分子目录，单篇聚焦单一概念。

## 目录索引

| 子模块 | 细分专题 | 掌握深度 |
| :--- | :--- | :--- |
| [01 · Python 与 C++ 运行时](01-python-and-cpp/README.md) | `01-python-runtime`、`02-modern-cpp-core`、`03-cpp-concurrency`、`04-pybind11`（16 篇）+ `05-nanobind-and-rust`（占位） | 【手写/熟练】 |
| [02 · Infra 高频手撕](02-infra-coding/README.md) | `01-cache`、`02-radix-tree`、`03-queues-and-schedulers`、`04-rate-limiting`、`05-memory-pool`（11 篇） | 【手写/熟练】 |
| [03 · 操作系统与工程环境](03-os-and-env/README.md) | `01-process-and-numa`、`02-memory-and-zerocopy`、`03-io-multiplexing`、`04-linux-and-docker`（10 篇） | 【原理/实操】 |

## 关联实操

- 可编译运行的手撕代码与单测后续放在 [`07-Labs/01-infra-coding/`](../07-Labs/01-infra-coding/README.md) 下对应目录。

---

[下一模块：02 · LLM & Hardware](../02-LLM-and-Hardware/README.md) · [项目架构文档](../ai_infra.md)
