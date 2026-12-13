# AI_Infrastructure 项目架构与目录全景

> **仓库定位**：面向**大模型推理引擎**、**底层算子与图编译**及**分布式网算协同**的系统学习仓库，采用「**顶层模块 → 子模块 → 专题子目录 → 原子笔记**」分层组织，严格遵循自底向上的学习依赖链。
>
> **当前规模**：共 **120 篇**原子笔记（`01-Foundations` 37 篇、`02-LLM-and-Hardware` 22 篇、`03-Kernels-and-Optimization` 11 篇、`04-Inference-Engines` 42 篇、`05-Distributed-and-PD-Serving` 4 篇、`06-Profiling-and-Benchmarking` 4 篇），其余规划主题已建立占位子目录；配合 Obsidian 进度面板（[PROGRESS.md](PROGRESS.md)）与本地源码快照（`repos/`）。

---

## 顶层架构总览

```text
AI_Infrastructure/
├── 01-Foundations/                  # 第一层：计算机底层底座（Python/C++ 运行时、Infra 手撕、OS 与环境）
├── 02-LLM-and-Hardware/             # 第二层：大模型推理机理与硬件底座（LLM 架构/Roofline、GPU/拓扑、CUDA/PyTorch）
├── 03-Kernels-and-Optimization/     # 第三层：底层算子、图编译与算法优化（Attention/Triton/CUTLASS、量化、投机采样）
├── 04-Inference-Engines/            # 第四层：主流推理引擎架构与源码（核心机制、vLLM V1、SGLang）
├── 05-Distributed-and-PD-Serving/   # 第五层：分布式并行、通信与 PD 分离（TP/EP/CP、NCCL/DeepEP、RDMA、PD/KV 传输）
├── 06-Profiling-and-Benchmarking/   # 第六层：全栈性能剖析与回归压测（nsys/ncu/PyTorch Profiler、EvalScope/GenAI-Perf）
├── 07-Labs/                         # 第七层：可运行工程实验、手撕代码、压测脚本与异构后端适配
├── repos/                           # 第三方源码快照（供第四章源码精读行级跳转）
├── ai_infra.md                      # 本文：项目架构与完整目录索引
├── PROGRESS.md / PROGRESS.base      # Obsidian 学习进度总览与自动统计视图
├── README.md / README.zh-CN.md      # 英文 / 简体中文仓库主页
└── .gitignore                       # Git 忽略规则（权重、编译产物、缓存等）
```

### 根目录核心文件说明

| 文件 / 目录 | 作用 |
| :--- | :--- |
| [README.md](README.md) / [README.zh-CN.md](README.zh-CN.md) | 仓库双语入口导航，概览七层模块与使用方式 |
| [ai_infra.md](ai_infra.md) | 项目架构文档：列出全部目录、子目录、文件及各子目录讲解内容 |
| [PROGRESS.md](PROGRESS.md) / [PROGRESS.base](PROGRESS.base) | 基于每篇笔记 frontmatter（`module` / `submodule` / `topic` / `done`）的 Obsidian 进度追踪表 |
| [repos/](repos/) | 本地只读源码快照，含 [`repos/vllm/`](repos/vllm/) |

---

## 一、`01-Foundations/` — 计算机底层底座（37 篇）

> **定位**：聚焦直接影响大模型推理延迟、内存拷贝、并发安全与进程间通信的底层运行时机制与高频工程手撕。
> 入口：[01-Foundations/README.md](01-Foundations/README.md)

### 1.1 `01-python-and-cpp/` — Python 与 C++ 运行时（16 篇 + 1 占位）
入口：[01-python-and-cpp/README.md](01-Foundations/01-python-and-cpp/README.md)

- **`01-python-runtime/`** — **讲什么**：推理引擎控制面常用的 Python 异步事件循环、GIL 限制与多进程解耦、ZeroMQ/msgspec IPC 以及共享内存零拷贝。
  - [README.md](01-Foundations/01-python-and-cpp/01-python-runtime/README.md)
  - [01-Asyncio-Event-Loop.md](01-Foundations/01-python-and-cpp/01-python-runtime/01-Asyncio-Event-Loop.md) — `asyncio` 事件循环
  - [02-GIL-and-Multiprocessing.md](01-Foundations/01-python-and-cpp/01-python-runtime/02-GIL-and-Multiprocessing.md) — GIL 与多进程解耦
  - [03-ZeroMQ-and-Msgspec.md](01-Foundations/01-python-and-cpp/01-python-runtime/03-ZeroMQ-and-Msgspec.md) — ZeroMQ 与 `msgspec` 序列化
  - [04-SharedMemory-and-Mmap.md](01-Foundations/01-python-and-cpp/01-python-runtime/04-SharedMemory-and-Mmap.md) — SharedMemory 与 `mmap` 零拷贝通信
- **`02-modern-cpp-core/`** — **讲什么**：高性能系统编写必备的现代 C++ 内存与对象模型，包括智能指针、移动语义、缓存行对齐、虚表开销、STL 容器陷阱与 Lambda 生命周期。
  - [README.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/README.md)
  - [01-RAII-and-Smart-Pointers.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/01-RAII-and-Smart-Pointers.md) — RAII 与智能指针
  - [02-Move-Semantics-and-ZeroCopy.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/02-Move-Semantics-and-ZeroCopy.md) — 移动语义与零拷贝视图
  - [03-Memory-Layout-and-CacheLine.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/03-Memory-Layout-and-CacheLine.md) — 内存对齐与 Cache Line 伪共享
  - [04-Virtual-Table-and-Polymorphism.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/04-Virtual-Table-and-Polymorphism.md) — 虚函数表与多态开销
  - [05-STL-Containers-and-Pitfalls.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/05-STL-Containers-and-Pitfalls.md) — 常用 STL 容器布局与坑
  - [06-Lambda-and-Lifetime.md](01-Foundations/01-python-and-cpp/02-modern-cpp-core/06-Lambda-and-Lifetime.md) — Lambda 捕获与生命周期陷阱
- **`03-cpp-concurrency/`** — **讲什么**：多线程并发同步原语与无锁底层原理，涵盖互斥锁防死锁、条件变量虚假唤醒、原子 CAS/ABA 与 C++ 内存序。
  - [README.md](01-Foundations/01-python-and-cpp/03-cpp-concurrency/README.md)
  - [01-Mutex-and-Deadlock.md](01-Foundations/01-python-and-cpp/03-cpp-concurrency/01-Mutex-and-Deadlock.md) — 互斥锁与防死锁
  - [02-Condition-Variable.md](01-Foundations/01-python-and-cpp/03-cpp-concurrency/02-Condition-Variable.md) — 条件变量与虚假唤醒
  - [03-Atomic-and-CAS.md](01-Foundations/01-python-and-cpp/03-cpp-concurrency/03-Atomic-and-CAS.md) — 原子操作、CAS 与 ABA 问题
  - [04-Memory-Order.md](01-Foundations/01-python-and-cpp/03-cpp-concurrency/04-Memory-Order.md) — 内存序与指令重排
- **`04-pybind11/`** — **讲什么**：Python 调度层调用 C++/CUDA 扩展的胶水层机制，重点讲解绑定、GIL 释放及 Buffer/Tensor 零拷贝传递。
  - [README.md](01-Foundations/01-python-and-cpp/04-pybind11/README.md)
  - [01-Binding-and-GIL-Release.md](01-Foundations/01-python-and-cpp/04-pybind11/01-Binding-and-GIL-Release.md) — 模块绑定与释放 GIL
  - [02-ZeroCopy-Buffer-and-Tensor.md](01-Foundations/01-python-and-cpp/04-pybind11/02-ZeroCopy-Buffer-and-Tensor.md) — Buffer 与 Tensor 零拷贝传递
- **`05-nanobind-and-rust/`（占位 · 选修）** — **规划**：`nanobind` 轻量绑定对比与 Rust 在推理路由/网关中的基础应用。
  - [README.md](01-Foundations/01-python-and-cpp/05-nanobind-and-rust/README.md)

### 1.2 `02-infra-coding/` — Infra 高频手撕数据结构（11 篇）
入口：[02-infra-coding/README.md](01-Foundations/02-infra-coding/README.md)

- **`01-cache/`** — **讲什么**：O(1) 缓存淘汰结构设计与实现，是理解 KV Cache 块淘汰策略的基础。
  - [README.md](01-Foundations/02-infra-coding/01-cache/README.md)
  - [01-LRU-Cache.md](01-Foundations/02-infra-coding/01-cache/01-LRU-Cache.md) — LRU 缓存
  - [02-LFU-Cache.md](01-Foundations/02-infra-coding/01-cache/02-LFU-Cache.md) — LFU 缓存
- **`02-radix-tree/`** — **讲什么**：前缀复用核心数据结构（对应 SGLang RadixAttention），涵盖插入分裂、最长前缀匹配、引用计数加锁与自底向上淘汰。
  - [README.md](01-Foundations/02-infra-coding/02-radix-tree/README.md)
  - [01-Insert-Split-and-Match.md](01-Foundations/02-infra-coding/02-radix-tree/01-Insert-Split-and-Match.md) — 插入、节点分裂与最长前缀匹配
  - [02-RefCount-and-Eviction.md](01-Foundations/02-infra-coding/02-radix-tree/02-RefCount-and-Eviction.md) — 引用计数加锁与自底向上淘汰
- **`03-queues-and-schedulers/`** — **讲什么**：高并发消息队列与任务调度器实现，包括有界阻塞队列、无锁 SPSC RingBuffer 与防饥饿优先级调度器。
  - [README.md](01-Foundations/02-infra-coding/03-queues-and-schedulers/README.md)
  - [01-Bounded-Blocking-Queue.md](01-Foundations/02-infra-coding/03-queues-and-schedulers/01-Bounded-Blocking-Queue.md) — MPMC 有界阻塞队列
  - [02-LockFree-SPSC-RingBuffer.md](01-Foundations/02-infra-coding/03-queues-and-schedulers/02-LockFree-SPSC-RingBuffer.md) — 无锁 SPSC 环形缓冲区
  - [03-Priority-Scheduler.md](01-Foundations/02-infra-coding/03-queues-and-schedulers/03-Priority-Scheduler.md) — 防饥饿优先级调度器
- **`04-rate-limiting/`** — **讲什么**：推理网关与网络收发端常用的流量整形与限流算法。
  - [README.md](01-Foundations/02-infra-coding/04-rate-limiting/README.md)
  - [01-Token-Bucket.md](01-Foundations/02-infra-coding/04-rate-limiting/01-Token-Bucket.md) — 令牌桶限流
  - [02-Leaky-Bucket.md](01-Foundations/02-infra-coding/04-rate-limiting/02-Leaky-Bucket.md) — 漏桶限流
- **`05-memory-pool/`** — **讲什么**：固定块空闲链表（FreeList）与对象池实现，横向对比 vLLM `BlockPool` 的零分配管理思想。
  - [README.md](01-Foundations/02-infra-coding/05-memory-pool/README.md)
  - [01-Fixed-Block-FreeList.md](01-Foundations/02-infra-coding/05-memory-pool/01-Fixed-Block-FreeList.md) — 固定块内存池（FreeList）
  - [02-Object-Pool-and-BlockPool.md](01-Foundations/02-infra-coding/05-memory-pool/02-Object-Pool-and-BlockPool.md) — 对象池与 vLLM BlockPool 对比

### 1.3 `03-os-and-env/` — 操作系统与工程环境（10 篇）
入口：[03-os-and-env/README.md](01-Foundations/03-os-and-env/README.md)

- **`01-process-and-numa/`** — **讲什么**：进程/线程/协程模型、`fork` vs `spawn` 与写时复制（CUDA 上下文坑）以及 Linux NUMA 亲和性绑定。
  - [README.md](01-Foundations/03-os-and-env/01-process-and-numa/README.md)
  - [01-Process-Thread-Coroutine.md](01-Foundations/03-os-and-env/01-process-and-numa/01-Process-Thread-Coroutine.md) — 进程、线程与协程
  - [02-Fork-vs-Spawn-and-CoW.md](01-Foundations/03-os-and-env/01-process-and-numa/02-Fork-vs-Spawn-and-CoW.md) — CoW 与 `fork` / `spawn`
  - [03-Linux-NUMA-and-Affinity.md](01-Foundations/03-os-and-env/01-process-and-numa/03-Linux-NUMA-and-Affinity.md) — Linux NUMA 与 CPU 亲和性
- **`02-memory-and-zerocopy/`** — **讲什么**：操作系统虚实地址映射、大页、Pinned Memory 锁页异步 DMA，以及 `mmap` / `sendfile` / GDR 零拷贝路径。
  - [README.md](01-Foundations/03-os-and-env/02-memory-and-zerocopy/README.md)
  - [01-Virtual-Memory-and-PageTable.md](01-Foundations/03-os-and-env/02-memory-and-zerocopy/01-Virtual-Memory-and-PageTable.md) — 虚拟内存、页表与 HugePage
  - [02-Pinned-Memory-and-DMA.md](01-Foundations/03-os-and-env/02-memory-and-zerocopy/02-Pinned-Memory-and-DMA.md) — Pinned Memory 与异步 DMA
  - [03-ZeroCopy-Mmap-Sendfile-GDR.md](01-Foundations/03-os-and-env/02-memory-and-zerocopy/03-ZeroCopy-Mmap-Sendfile-GDR.md) — 零拷贝：`mmap`、`sendfile` 与 GDR
- **`03-io-multiplexing/`** — **讲什么**：高并发网络服务端底层事件驱动机制，对比 `select`/`poll`/`epoll` 与 LT/ET 非阻塞读写。
  - [README.md](01-Foundations/03-os-and-env/03-io-multiplexing/README.md)
  - [01-Select-Poll-Epoll.md](01-Foundations/03-os-and-env/03-io-multiplexing/01-Select-Poll-Epoll.md) — `select` / `poll` / `epoll` 机制对比
  - [02-LT-vs-ET-and-NonBlocking.md](01-Foundations/03-os-and-env/03-io-multiplexing/02-LT-vs-ET-and-NonBlocking.md) — LT vs ET 与非阻塞读写循环
- **`04-linux-and-docker/`** — **讲什么**：GPU 服务器日常运维排障命令（`nvidia-smi`、`dmesg`、网络/显存检查）与 Docker GPU 容器实操速查。
  - [README.md](01-Foundations/03-os-and-env/04-linux-and-docker/README.md)
  - [01-Linux-GPU-Troubleshooting.md](01-Foundations/03-os-and-env/04-linux-and-docker/01-Linux-GPU-Troubleshooting.md) — Linux 与 GPU 排障速查
  - [02-Docker-GPU-Container.md](01-Foundations/03-os-and-env/04-linux-and-docker/02-Docker-GPU-Container.md) — Docker GPU 容器常用命令

---

## 二、`02-LLM-and-Hardware/` — 大模型推理机理与硬件底座（22 篇 + 1 占位）

> **定位**：打通大模型前向推理数学模型（Transformer / MLA / MoE / Roofline）与 GPU 硬件执行模型、单机多卡拓扑及 CUDA/PyTorch 运行时。
> 入口：[02-LLM-and-Hardware/README.md](02-LLM-and-Hardware/README.md)

### 2.1 `01-llm-basics/` — 大模型推理机理（12 篇）
入口：[01-llm-basics/README.md](02-LLM-and-Hardware/01-llm-basics/README.md)

- **`01-core-concepts/`** — **讲什么**：Transformer 自回归推理张量流、MHA/GQA/MQA、Prefill vs Decode、KV Cache 原理、采样策略与推理核心指标（附配图 `asset/image.png`）。
  - [README.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/README.md)
  - [01-Transformer-Architecture.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/01-Transformer-Architecture.md) — Transformer 架构与推理张量流
  - [02-Attention-Mechanism.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/02-Attention-Mechanism.md) — Attention 机制与 MHA / GQA / MQA
  - [03-Prefill-and-Decode.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/03-Prefill-and-Decode.md) — Prefill 与 Decode 两阶段
  - [04-KV-Cache-Principles.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/04-KV-Cache-Principles.md) — KV Cache 原理与生命周期
  - [05-Sampling-Strategies.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/05-Sampling-Strategies.md) — Sampling 采样策略与执行链路
  - [06-LLM-Inference-Metrics.md](02-LLM-and-Hardware/01-llm-basics/01-core-concepts/06-LLM-Inference-Metrics.md) — LLM 推理性能指标（TTFT / TPOT / Throughput）
  - `asset/image.png` — 配图资源
- **`02-advanced-architectures/`** — **讲什么**：现代大模型推理必考架构，拆解 RoPE 位置编码工程细节、DeepSeek MLA 矩阵吸收、MoE 稀疏激活路由与混合线性/稀疏注意力。
  - [README.md](02-LLM-and-Hardware/01-llm-basics/02-advanced-architectures/README.md)
  - [01-RoPE.md](02-LLM-and-Hardware/01-llm-basics/02-advanced-architectures/01-RoPE.md) — RoPE 旋转位置编码与推理工程细节
  - [02-MLA.md](02-LLM-and-Hardware/01-llm-basics/02-advanced-architectures/02-MLA.md) — MLA（Multi-Head Latent Attention）与矩阵吸收
  - [03-MoE-Routing-and-Sparsity.md](02-LLM-and-Hardware/01-llm-basics/02-advanced-architectures/03-MoE-Routing-and-Sparsity.md) — MoE 稀疏激活与路由
  - [04-Hybrid-Linear-and-Sparse-Attention.md](02-LLM-and-Hardware/01-llm-basics/02-advanced-architectures/04-Hybrid-Linear-and-Sparse-Attention.md) — 混合架构与稀疏/线性注意力（SWA / Mamba / Linear Attention / DSA）
- **`03-roofline-and-math/`** — **讲什么**：手算权重与 KV Cache 显存体积、Prefill/Decode FLOPs、算术强度（Arithmetic Intensity）与 Roofline 拐点判定。
  - [README.md](02-LLM-and-Hardware/01-llm-basics/03-roofline-and-math/README.md)
  - [01-Memory-and-KV-Cache-Math.md](02-LLM-and-Hardware/01-llm-basics/03-roofline-and-math/01-Memory-and-KV-Cache-Math.md) — 显存占用与 KV Cache 体积手算
  - [02-FLOPs-and-Roofline-Model.md](02-LLM-and-Hardware/01-llm-basics/03-roofline-and-math/02-FLOPs-and-Roofline-Model.md) — FLOPs、算术强度与 Roofline 模型

### 2.2 `02-gpu-and-runtime/` — GPU 硬件、拓扑与运行时（10 篇 + 1 占位）
入口：[02-gpu-and-runtime/README.md](02-LLM-and-Hardware/02-gpu-and-runtime/README.md)

- **`01-gpu-architecture/`** — **讲什么**：GPU 整卡硬件组成与软硬件映射、SM 四分区微架构与 Tensor Core/SFU 算力鸿沟、HBM 合并访存与 `LDG.128`/Bank Conflict/`cp.async` 异步流水线、ITS/Warp Shuffle 片内通信，以及 Occupancy/Wave Quantization/Warp Stalls 性能诊断（5 篇）。
  - [README.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/README.md)
  - [00-GPU-Hardware-Composition.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/00-GPU-Hardware-Composition.md) — GPU 整卡硬件组成与宏观架构
  - [01-SM-Microarchitecture-and-Tensor-Core.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/01-SM-Microarchitecture-and-Tensor-Core.md) — SM 微架构、Tensor Core 与存储层级
  - [02-Memory-Access-and-Async-Pipeline.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/02-Memory-Access-and-Async-Pipeline.md) — 合并访存、Bank Conflict 与异步流水线
  - [03-Warp-Execution-and-Communication.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/03-Warp-Execution-and-Communication.md) — Warp 执行模型与片内通信原语
  - [04-Occupancy-Wave-Quantization-and-Stalls.md](02-LLM-and-Hardware/02-gpu-and-runtime/01-gpu-architecture/04-Occupancy-Wave-Quantization-and-Stalls.md) — Occupancy、Wave Quantization 与 Warp Stalls
- **`02-hopper-blackwell-and-topology/`（占位）** — **规划**：Hopper / Blackwell 架构特性（WGMMA / TMA / TMEM / FP8 / FP4）与单机多卡拓扑（NVLink / NVSwitch / PCIe / NUMA 避坑）。
  - [README.md](02-LLM-and-Hardware/02-gpu-and-runtime/02-hopper-blackwell-and-topology/README.md)
- **`03-cuda-execution/`** — **讲什么**：CPU–GPU 命令队列、CUDA Stream/Event 异步重叠、CUDA Graph 捕获重放消除 CPU Launch Bound，以及 vLLM V1 的 Piecewise CUDA Graph。
  - [README.md](02-LLM-and-Hardware/02-gpu-and-runtime/03-cuda-execution/README.md)
  - [01-CUDA-Stream-Event-and-Overlap.md](02-LLM-and-Hardware/02-gpu-and-runtime/03-cuda-execution/01-CUDA-Stream-Event-and-Overlap.md) — CUDA Stream、Event 与重叠执行
  - [02-CUDA-Graph.md](02-LLM-and-Hardware/02-gpu-and-runtime/03-cuda-execution/02-CUDA-Graph.md) — CUDA Graph 原理与使用限制
  - [03-Piecewise-CUDA-Graph.md](02-LLM-and-Hardware/02-gpu-and-runtime/03-cuda-execution/03-Piecewise-CUDA-Graph.md) — vLLM V1 的 Piecewise CUDA Graph
- **`04-pytorch-runtime/`** — **讲什么**：PyTorch Caching Allocator 分池与外部碎片治理，以及 `torch.compile`（Dynamo / Guard / Graph Break / Inductor）算子融合基础。
  - [README.md](02-LLM-and-Hardware/02-gpu-and-runtime/04-pytorch-runtime/README.md)
  - [01-PyTorch-Caching-Allocator.md](02-LLM-and-Hardware/02-gpu-and-runtime/04-pytorch-runtime/01-PyTorch-Caching-Allocator.md) — PyTorch Caching Allocator 与显存碎片
  - [02-Torch-Compile-and-Fusion.md](02-LLM-and-Hardware/02-gpu-and-runtime/04-pytorch-runtime/02-Torch-Compile-and-Fusion.md) — `torch.compile` 与算子融合

---

## 三、`03-Kernels-and-Optimization/` — 底层算子、图编译与算法优化（11 篇 + 2 占位）

> **定位**：聚焦算子级 IO-Aware 访存优化、自定义融合算子、图编译协同，以及低比特量化与投机采样加速。
> 入口：[03-Kernels-and-Optimization/README.md](03-Kernels-and-Optimization/README.md)

- **`01-attention-kernels/`** — **讲什么**：四大核心注意力算子思想演进——Online Softmax、FlashAttention 分块 IO 优化、PagedAttention 分页寻址与 FlashDecoding 长序列 Split-KV。
  - [README.md](03-Kernels-and-Optimization/01-attention-kernels/README.md)
  - [00-Online-Softmax.md](03-Kernels-and-Optimization/01-attention-kernels/00-Online-Softmax.md) — Online Softmax 与分块归约
  - [01-FlashAttention.md](03-Kernels-and-Optimization/01-attention-kernels/01-FlashAttention.md) — FlashAttention 分块计算与 IO 优化
  - [02-PagedAttention.md](03-Kernels-and-Optimization/01-attention-kernels/02-PagedAttention.md) — PagedAttention 内核访存与寻址
  - [03-FlashDecoding.md](03-Kernels-and-Optimization/01-attention-kernels/03-FlashDecoding.md) — FlashDecoding（长上下文 Split-KV 并行）
- **`02-triton-basics/`** — **讲什么**：Triton 块级编程模型、访存指针抽象，以及 Fused Softmax / RMSNorm 轻量手写思路。
  - [README.md](03-Kernels-and-Optimization/02-triton-basics/README.md)
  - [01-Triton-Programming-Model.md](03-Kernels-and-Optimization/02-triton-basics/01-Triton-Programming-Model.md) — Triton 编程模型与访存抽象
  - [02-Fused-Softmax-and-RMSNorm.md](03-Kernels-and-Optimization/02-triton-basics/02-Fused-Softmax-and-RMSNorm.md) — Fused Softmax 与 RMSNorm 实战思路
- **`03-quantization/`** — **讲什么**：从线性量化数学映射、分组粒度与离群值治理（AWQ/SmoothQuant/FP8 `E4M3`）出发，算清 W4A16、FP8 权重及 FP8 KV Cache 的带宽与算力权衡（3 篇）。
  - [README.md](03-Kernels-and-Optimization/03-quantization/README.md)
  - [00-Quantization-Fundamentals.md](03-Kernels-and-Optimization/03-quantization/00-Quantization-Fundamentals.md) — 量化基础：数学映射、分组粒度与离群值治理
  - [01-Weight-Quant-W4A16-and-FP8.md](03-Kernels-and-Optimization/03-quantization/01-Weight-Quant-W4A16-and-FP8.md) — 权重量化：W4A16 与 FP8
  - [02-FP8-KV-Cache-Math.md](03-Kernels-and-Optimization/03-quantization/02-FP8-KV-Cache-Math.md) — FP8 KV Cache 收益与权衡
- **`04-speculative-decoding/`** — **讲什么**：投机采样无损验证证明，以及从独立 Draft 模型到 EAGLE 与 DeepSeek MTP 的演进。
  - [README.md](03-Kernels-and-Optimization/04-speculative-decoding/README.md)
  - [01-Speculative-Decoding.md](03-Kernels-and-Optimization/04-speculative-decoding/01-Speculative-Decoding.md) — 投机采样原理与无损证明
  - [02-MTP-and-EAGLE.md](03-Kernels-and-Optimization/04-speculative-decoding/02-MTP-and-EAGLE.md) — 从独立小模型到 EAGLE 与 DeepSeek MTP
- **`05-cutlass-and-fused-kernels/`（占位）** — **规划**：CUTLASS / CuTe、FlashAttention v3（TMA 流水线）、FlashInfer、MLA/GQA 融合算子与自定义 `RMSNorm + RoPE + Quant` 融合。
  - [README.md](03-Kernels-and-Optimization/05-cutlass-and-fused-kernels/README.md)
- **`06-graph-compilation/`（占位）** — **规划**：vLLM 自定义 FX Graph Pass、`SymInt` 动态符号编译缓存，以及 TorchInductor vs TensorRT vs TVM/XLA 跨编译器对比。
  - [README.md](03-Kernels-and-Optimization/06-graph-compilation/README.md)

---

## 四、`04-Inference-Engines/` — 主流推理引擎架构与源码（42 篇 + 1 占位）

> **定位**：由通用引擎核心机制过渡到工业级 vLLM V1 源码精读，并预留 SGLang 横向对照。
> 入口：[04-Inference-Engines/README.md](04-Inference-Engines/README.md)

### 4.1 `core-mechanisms/` — 推理引擎五大通用核心机制（5 篇）
> **讲什么**：抽离具体框架代码，用手工推演与协作关系讲清推理引擎的五项基石机制。

- [README.md](04-Inference-Engines/core-mechanisms/README.md)
- [01-Scheduler.md](04-Inference-Engines/core-mechanisms/01-Scheduler.md) — Scheduler 调度主循环
- [02-Continuous-Batching.md](04-Inference-Engines/core-mechanisms/02-Continuous-Batching.md) — Continuous Batching 连续批处理
- [03-Paged-KV-Cache.md](04-Inference-Engines/core-mechanisms/03-Paged-KV-Cache.md) — Paged KV Cache 分页管理
- [04-Prefix-Cache.md](04-Inference-Engines/core-mechanisms/04-Prefix-Cache.md) — Prefix Cache 前缀复用
- [05-Chunked-Prefill.md](04-Inference-Engines/core-mechanisms/05-Chunked-Prefill.md) — Chunked Prefill 分块预填充

### 4.2 `vllm-v1/` — vLLM V1 源码分层精读（37 篇，含 `00` 纵览 + `01`–`07` 七章）
入口：[vllm-v1/README.md](04-Inference-Engines/vllm-v1/README.md) · [00-Overview.md](04-Inference-Engines/vllm-v1/00-Overview.md)（源码纵览）

- **`01-Inference-Entry/`** — **讲什么**：离线 `LLM` 门面初始化、Prompt 渲染与分词校验、`LLMEngine` 边界及 `OutputProcessor` 增量解码与停止串处理（6 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Overview.md)
  - `Core-Modules/`：
    - [01-LLM-and-Offline-Flow.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/01-LLM-and-Offline-Flow.md) — LLM 初始化与离线推理编排
    - [02-Renderer-and-EngineInput.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/02-Renderer-and-EngineInput.md) — Renderer 与输入表示
    - [03-InputProcessor-and-EngineCoreRequest.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/03-InputProcessor-and-EngineCoreRequest.md) — InputProcessor 与请求构造
    - [04-LLMEngine-and-Core-Boundary.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/04-LLMEngine-and-Core-Boundary.md) — LLMEngine 与核心边界
    - [05-OutputProcessor-and-Detokenization.md](04-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/05-OutputProcessor-and-Detokenization.md) — 输出处理与文本还原
- **`02-Engine-Core/`** — **讲什么**：`EngineCore` 组件装配顺序、请求接纳、同步 `step` 闭环、ZMQ 客户端/多进程循环（`InprocClient` / `SyncMPClient` / `EngineCoreProc`）及双队列取消机制（6 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/02-Engine-Core/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Overview.md)
  - `Core-Modules/`：
    - [01-EngineCore-and-Initialization.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/01-EngineCore-and-Initialization.md) — EngineCore 与初始化
    - [02-Request-and-Admission.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/02-Request-and-Admission.md) — Request 与请求接收
    - [03-Step-and-Execution-Loop.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/03-Step-and-Execution-Loop.md) — Step 与执行闭环
    - [04-Core-Client-and-Process-Loop.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/04-Core-Client-and-Process-Loop.md) — 核心客户端与进程循环
    - [05-Completion-and-Abort.md](04-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/05-Completion-and-Abort.md) — 完成与取消的核心交接
- **`03-Scheduler/`** — **讲什么**：`Request` 状态机与双索引队列、Token Budget 与 Chunked Prefill 预算裁剪、WAITING 接纳、KV 不足抢占重算，以及逐 token 判停与退场（6 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/03-Scheduler/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/03-Scheduler/Overview.md)
  - `Core-Modules/`：
    - [01-Request-and-Queues.md](04-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/01-Request-and-Queues.md) — Request 与调度队列
    - [02-Token-Budget-and-Running-Schedule.md](04-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/02-Token-Budget-and-Running-Schedule.md) — Token 进度与 RUNNING 请求预算
    - [03-Waiting-Admission-and-Continuous-Batching.md](04-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/03-Waiting-Admission-and-Continuous-Batching.md) — WAITING 接纳与连续批处理
    - [04-KV-Constraints-and-Preemption.md](04-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/04-KV-Constraints-and-Preemption.md) — KV 接口约束、抢占选择与恢复
    - [05-Result-and-Completion.md](04-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/05-Result-and-Completion.md) — 结果更新、判停与请求退场
- **`04-KV-Cache-Management/`** — **讲什么**：`KVCacheSpec → Group → Config` 容量规划、`BlockPool` 双向空闲队列与引用计数、请求块账本、链式前缀哈希复用与 LRU 淘汰及安全回收（6 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Overview.md)
  - `Core-Modules/`：
    - [01-Spec-Groups-and-Capacity.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/01-Spec-Groups-and-Capacity.md) — 规格、分组与容量
    - [02-Block-Pool-and-References.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/02-Block-Pool-and-References.md) — 块池与引用计数
    - [03-Allocation-and-Request-Blocks.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/03-Allocation-and-Request-Blocks.md) — 请求块与增量分配
    - [04-Prefix-Cache-and-Eviction.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/04-Prefix-Cache-and-Eviction.md) — 前缀缓存与淘汰
    - [05-Release-and-Block-Ledger.md](04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/05-Release-and-Block-Ledger.md) — 释放与块账本
- **`05-Model-and-Weight-Loading/`** — **讲什么**：Worker 设备与模型构造、`safetensors` 流式权重加载与 QKV/GateUp 融合映射、上限 `profile_run` 显存探测、`int8` 物理 KV 缓冲绑定与冷启动预热（6 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Overview.md)
  - `Core-Modules/`：
    - [01-Worker-and-Model-Construction.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/01-Worker-and-Model-Construction.md) — Worker 与模型构造
    - [02-Weight-Files-and-Loading.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/02-Weight-Files-and-Loading.md) — 权重文件与加载流程
    - [03-Weight-Mapping-and-Postprocessing.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/03-Weight-Mapping-and-Postprocessing.md) — 权重映射与后处理
    - [04-Memory-Profiling-and-KV-Initialization.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/04-Memory-Profiling-and-KV-Initialization.md) — 显存探测与 KV 张量初始化
    - [05-Eager-Warmup-and-Readiness.md](04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/05-Eager-Warmup-and-Readiness.md) — 基础预热与就绪检查
- **`06-Model-Execution/`** — **讲什么**：Worker 侧 `InputBatch` Persistent Batch 差量维护与 `condense()`、`CpuGpuBuffer` 异步 H2D、GPU Triton `slot_mapping` 计算、`ForwardContext` 上下文注入，以及 `execute_model`/`sample_tokens` 两阶段协议与同步点（3 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/06-Model-Execution/README.md) · [Overview.md](04-Inference-Engines/vllm-v1/06-Model-Execution/Overview.md)
  - `Core-Modules/`：
    - [01-Persistent-Batch-and-Input-Preparation.md](04-Inference-Engines/vllm-v1/06-Model-Execution/Core-Modules/01-Persistent-Batch-and-Input-Preparation.md) — Persistent Batch 与输入张量准备
    - [02-Forward-Context-and-Two-Phase-Sampling.md](04-Inference-Engines/vllm-v1/06-Model-Execution/Core-Modules/02-Forward-Context-and-Two-Phase-Sampling.md) — ForwardContext 与两阶段采样交接
- **`07-Runtime-Optimizations/`** — **讲什么**：vLLM V1 消除 CPU 调度气泡的核心异步与投机调度机制——`batch_queue` 多批在途、`AsyncScheduler` 输出占位与抢占 Stale Output、投机采样调度对齐与动态 K（3 篇）。
  - [README.md](04-Inference-Engines/vllm-v1/07-Runtime-Optimizations/README.md)
  - `Core-Modules/`：
    - [01-Batch-Queue.md](04-Inference-Engines/vllm-v1/07-Runtime-Optimizations/Core-Modules/01-Batch-Queue.md) — Batch Queue 与多批在途
    - [02-Async-Scheduling.md](04-Inference-Engines/vllm-v1/07-Runtime-Optimizations/Core-Modules/02-Async-Scheduling.md) — 异步调度、输出占位与抢占 Stale Output
    - [03-Speculative-Decoding-Scheduling.md](04-Inference-Engines/vllm-v1/07-Runtime-Optimizations/Core-Modules/03-Speculative-Decoding-Scheduling.md) — 投机采样调度、CUDA Graph 对齐与动态 K

### 4.3 `sglang/` — SGLang 架构对比（占位）
- **`sglang/`（占位）** — SGLang 架构对比：RadixAttention、Zero-Overhead Scheduler 与 MoE/PD 实践 · [README.md](04-Inference-Engines/sglang/README.md)

---

## 五、`05-Distributed-and-PD-Serving/` — 分布式并行、通信与 PD 分离（4 篇 + 3 占位）

> **定位**：聚焦多机多卡大模型推理的并行通信、RDMA 智算网络、PD 分离与集群路由。
> 入口：[05-Distributed-and-PD-Serving/README.md](05-Distributed-and-PD-Serving/README.md)

- **`01-parallelism/`（占位）** — **规划**：TP / EP / PP / DP / CP（RingAttention）/ SP 并行原理、DP Attention + EP FFN、EPLB 专家负载均衡与通信量手算公式 · [README.md](05-Distributed-and-PD-Serving/01-parallelism/README.md)
- **`02-collective-and-moe-comm/`（占位）** — **规划**：AllReduce / AllGather / ReduceScatter / All-to-All 算法拓扑（Ring / Tree / NVLS）、NCCL / RCCL、`nccl-tests`、DeepEP、NVSHMEM 与计算通信 Overlap · [README.md](05-Distributed-and-PD-Serving/02-collective-and-moe-comm/README.md)
- **`03-rdma-and-ai-networking/`（占位）** — **规划**：机内 NVLink/NVSwitch vs 机间 IB/RoCEv2、GPUDirect RDMA 与 Verbs、RoCEv2 无损流控（PFC / ECN / DCQCN / QoS）与 `perftest` · [README.md](05-Distributed-and-PD-Serving/03-rdma-and-ai-networking/README.md)
- **`04-pd-disaggregation-and-serving/`** — **讲什么**：PD 分离架构全景与 xPyD/逐层 KV 传输、`KVConnector` 调度器状态机、DP Prefill Balancing 步调对齐与 KV Cache Events 集群路由推流（已完成 4 篇）。
  - [README.md](05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/README.md)
  - [00-PD-Disaggregation-Overview.md](05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/00-PD-Disaggregation-Overview.md) — PD 分离架构总览：为什么拆分、如何传 KV 与集群路由全景
  - [01-KVConnector-and-PD-Scheduler-State-Machine.md](05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/01-KVConnector-and-PD-Scheduler-State-Machine.md) — KVConnector 与 PD 分离调度器状态机
  - [02-DP-Prefill-Balancing.md](05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/02-DP-Prefill-Balancing.md) — DP Prefill Balancing：跨 Rank 步调对齐与 Prefill 节流
  - [03-KV-Cache-Events-and-Aware-Routing.md](05-Distributed-and-PD-Serving/04-pd-disaggregation-and-serving/03-KV-Cache-Events-and-Aware-Routing.md) — KV Cache Events 与集群感知路由协同

---

## 六、`06-Profiling-and-Benchmarking/` — 全栈性能剖析与回归压测（4 篇 + 2 占位）

> **定位**：贯穿单机算子、引擎调度与分布式集群的性能工程闭环，涵盖 `nsys` / `ncu` / PyTorch Profiler 联合定位与自动化回归压测基准。
> 入口：[06-Profiling-and-Benchmarking/README.md](06-Profiling-and-Benchmarking/README.md)

- **`01-profiling-tools/`** — **讲什么**：真机性能诊断工具链实战，读懂 `nsys` Timeline 与 PyTorch Profiler / Chrome Trace，定位调度气泡、访存瓶颈与通信等待。
  - [README.md](06-Profiling-and-Benchmarking/01-profiling-tools/README.md)
  - [01-Nsight-Systems-Timeline.md](06-Profiling-and-Benchmarking/01-profiling-tools/01-Nsight-Systems-Timeline.md) — Nsight Systems（`nsys`）Timeline 读图
  - [02-PyTorch-Profiler-and-Kineto.md](06-Profiling-and-Benchmarking/01-profiling-tools/02-PyTorch-Profiler-and-Kineto.md) — PyTorch Profiler 与 Chrome Trace
- **`02-benchmark-methodology/`** — **讲什么**：推理服务压测的 SLO 指标体系、泊松到达流量建模，以及常见 Benchmark 失真陷阱避坑。
  - [README.md](06-Profiling-and-Benchmarking/02-benchmark-methodology/README.md)
  - [01-Metrics-and-Traffic-Models.md](06-Profiling-and-Benchmarking/02-benchmark-methodology/01-Metrics-and-Traffic-Models.md) — 核心 SLO 指标与流量建模
  - [02-Benchmark-Pitfalls.md](06-Profiling-and-Benchmarking/02-benchmark-methodology/02-Benchmark-Pitfalls.md) — 推理 Benchmark 常见失真与避坑
- **`03-ncu-and-roofline-analysis/`（占位）** — **规划**：Nsight Compute（`ncu`）单 Kernel 微架构剖析、Roofline 实测对齐与 `nsys` + `ncu` 联合定位。
  - [README.md](06-Profiling-and-Benchmarking/03-ncu-and-roofline-analysis/README.md)
- **`04-automated-regression-bench/`（占位）** — **规划**：EvalScope / GenAI-Perf 自动化压测与覆盖 TTFT / TPOT / ITL / Goodput 的回归基准。
  - [README.md](06-Profiling-and-Benchmarking/04-automated-regression-bench/README.md)

---

## 七、`07-Labs/` — 实操实验、压测脚本与异构后端（4 占位）

> **定位**：存放与 `01`–`06` 理论和源码笔记配套的可编译/可运行代码、手撕单测、算子实验、压测脚本与异构后端适配。
> 入口：[07-Labs/README.md](07-Labs/README.md)

- **`01-infra-coding/`（占位）** — Infra 手撕实现与单测 · [README.md](07-Labs/01-infra-coding/README.md)
- **`02-kernels-and-runtime/`（占位）** — CUDA / Triton 算子、CUDA Graph 与量化实验 · [README.md](07-Labs/02-kernels-and-runtime/README.md)
- **`03-serving-and-benchmarks/`（占位）** — 推理服务压测、`nsys`/`ncu` 抓取与 `nccl-tests` 脚本 · [README.md](07-Labs/03-serving-and-benchmarks/README.md)
- **`04-heterogeneous-backends/`（占位 · 选修）** — 昇腾（Ascend / CANN）/ 寒武纪等国产芯片推理适配实验 · [README.md](07-Labs/04-heterogeneous-backends/README.md)

---

## 八、`repos/` — 本地只读源码快照

> **定位**：供 `04-Inference-Engines/` 源码精读笔记进行精确文件路径与行号跳转的只读快照，不作为项目开发目录修改。

- [`repos/vllm/`](repos/vllm/) — vLLM 源码快照（对应 `04-Inference-Engines/vllm-v1/` 的全部源码链接）
