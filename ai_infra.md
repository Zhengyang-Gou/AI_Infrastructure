# AI_Infrastructure 项目架构与目录全景

> **仓库定位**：面向**大模型推理引擎**与**分布式网算协同**的系统学习仓库，采用「**顶层模块 → 子模块 → 专题子目录 → 原子笔记**」分层组织。
>
> **当前规模**：共 **111 篇**原子笔记（`01-Foundations` 37 篇、`02-LLM-and-GPU-Systems` 33 篇、`03-Inference-Engines` 41 篇），配合 Obsidian 进度面板（[PROGRESS.md](PROGRESS.md)）与本地源码快照（`repos/`）。

---

## 顶层架构总览

```text
AI_Infrastructure/
├── 01-Foundations/                  # 第一层：计算机底层底座（Python/C++ 运行时、Infra 手撕、OS 与环境）
├── 02-LLM-and-GPU-Systems/          # 第二层：GPU 与单机大模型（推理机理、CUDA 运行时、算子量化、Profiling）
├── 03-Inference-Engines/            # 第三层：推理引擎核心层（通用调度/KV 机制、vLLM V1 源码精读）
├── 04-Distributed-and-Networking/   # 第四层：分布式与集群网络（并行范式、NCCL/DeepEP、RDMA、PD 分离）
├── 05-Labs/                         # 第五层：可运行工程实验、手撕代码与压测脚本
├── repos/                           # 第三方源码快照（供第三章源码精读行级跳转）
├── ai_infra.md                      # 本文：项目架构与完整目录索引
├── PROGRESS.md / PROGRESS.base      # Obsidian 学习进度总览与自动统计视图
├── README.md / README.zh-CN.md      # 英文 / 简体中文仓库主页
└── .gitignore                       # Git 忽略规则（权重、编译产物、缓存等）
```

### 根目录核心文件说明

| 文件 / 目录 | 作用 |
| :--- | :--- |
| [README.md](README.md) / [README.zh-CN.md](README.zh-CN.md) | 仓库双语入口导航，概览五层模块与使用方式 |
| [ai_infra.md](ai_infra.md) | 项目架构文档：列出全部目录、子目录、文件及各子目录讲解内容 |
| [PROGRESS.md](PROGRESS.md) / [PROGRESS.base](PROGRESS.base) | 基于每篇笔记 frontmatter（`module` / `submodule` / `topic` / `done`）的 Obsidian 进度追踪表 |
| [repos/](repos/) | 本地只读源码快照，含 [`repos/vllm/`](repos/vllm/) 与 [`repos/nano-vllm/`](repos/nano-vllm/) |

---

## 一、`01-Foundations/` — 计算机底层底座（37 篇）

> **定位**：聚焦直接影响大模型推理延迟、内存拷贝、并发安全与进程间通信的底层运行时机制与高频工程手撕。
> 入口：[01-Foundations/README.md](01-Foundations/README.md)

### 1.1 `01-python-and-cpp/` — Python 与 C++ 运行时（16 篇）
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

## 二、`02-LLM-and-GPU-Systems/` — GPU 与大模型单机层（33 篇）

> **定位**：回答单卡跑大模型的四个核心问题——显存吃在哪、计算慢在哪、怎么在不卷手写汇编的前提下提速、怎么用工具抓出真实瓶颈。
> 入口：[02-LLM-and-GPU-Systems/README.md](02-LLM-and-GPU-Systems/README.md)

### 2.1 `01-llm-basics/` — 大模型推理机理（11 篇）
入口：[01-llm-basics/README.md](02-LLM-and-GPU-Systems/01-llm-basics/README.md)

- **`01-core-concepts/`** — **讲什么**：Transformer 自回归推理张量流、MHA/GQA/MQA、Prefill vs Decode、KV Cache 原理、采样策略与推理核心指标（附配图 `asset/image.png`）。
  - [README.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/README.md)
  - [01-Transformer-Architecture.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/01-Transformer-Architecture.md) — Transformer 架构与推理张量流
  - [02-Attention-Mechanism.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/02-Attention-Mechanism.md) — Attention 机制与 MHA / GQA / MQA
  - [03-Prefill-and-Decode.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/03-Prefill-and-Decode.md) — Prefill 与 Decode 两阶段
  - [04-KV-Cache-Principles.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/04-KV-Cache-Principles.md) — KV Cache 原理与生命周期
  - [05-Sampling-Strategies.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/05-Sampling-Strategies.md) — Sampling 采样策略与执行链路
  - [06-LLM-Inference-Metrics.md](02-LLM-and-GPU-Systems/01-llm-basics/01-core-concepts/06-LLM-Inference-Metrics.md) — LLM 推理性能指标（TTFT / TPOT / Throughput）
  - `asset/image.png` — 配图资源
- **`02-advanced-architectures/`** — **讲什么**：现代大模型推理必考架构，拆解 RoPE 位置编码工程细节、DeepSeek MLA 矩阵吸收与 MoE 稀疏激活路由。
  - [README.md](02-LLM-and-GPU-Systems/01-llm-basics/02-advanced-architectures/README.md)
  - [01-RoPE.md](02-LLM-and-GPU-Systems/01-llm-basics/02-advanced-architectures/01-RoPE.md) — RoPE 旋转位置编码与推理工程细节
  - [02-MLA.md](02-LLM-and-GPU-Systems/01-llm-basics/02-advanced-architectures/02-MLA.md) — MLA（Multi-Head Latent Attention）与矩阵吸收
  - [03-MoE-Routing-and-Sparsity.md](02-LLM-and-GPU-Systems/01-llm-basics/02-advanced-architectures/03-MoE-Routing-and-Sparsity.md) — MoE 稀疏激活与路由
- **`03-roofline-and-math/`** — **讲什么**：手算权重与 KV Cache 显存体积、Prefill/Decode FLOPs、算术强度与 Roofline 拐点判定。
  - [README.md](02-LLM-and-GPU-Systems/01-llm-basics/03-roofline-and-math/README.md)
  - [01-Memory-and-KV-Cache-Math.md](02-LLM-and-GPU-Systems/01-llm-basics/03-roofline-and-math/01-Memory-and-KV-Cache-Math.md) — 显存占用与 KV Cache 体积手算
  - [02-FLOPs-and-Roofline-Model.md](02-LLM-and-GPU-Systems/01-llm-basics/03-roofline-and-math/02-FLOPs-and-Roofline-Model.md) — FLOPs、算术强度与 Roofline 模型

### 2.2 `02-gpu-and-runtime/` — GPU 硬件与运行时（8 篇）
入口：[02-gpu-and-runtime/README.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/README.md)

- **`01-gpu-architecture/`** — **讲什么**：GPU 计算与存储硬件模型（SM、Warp、HBM/SRAM、Tensor Core），合并访存、Bank Conflict、分支发散与 Occupancy 权衡。
  - [README.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/01-gpu-architecture/README.md)
  - [01-SM-Warp-and-Memory-Hierarchy.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/01-gpu-architecture/01-SM-Warp-and-Memory-Hierarchy.md) — SM、Warp 与存储带宽层级
  - [02-Coalescing-and-BankConflict.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/01-gpu-architecture/02-Coalescing-and-BankConflict.md) — 合并访存与 Shared Memory Bank Conflict
  - [03-Warp-Divergence-and-Occupancy.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/01-gpu-architecture/03-Warp-Divergence-and-Occupancy.md) — Warp Divergence 与 Occupancy 权衡
- **`02-cuda-execution/`** — **讲什么**：CUDA Stream/Event 异步重叠、CUDA Graph 捕获重放消除 CPU Launch Bound，以及 vLLM V1 的 Piecewise CUDA Graph。
  - [README.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/02-cuda-execution/README.md)
  - [01-CUDA-Stream-Event-and-Overlap.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/02-cuda-execution/01-CUDA-Stream-Event-and-Overlap.md) — CUDA Stream、Event 与重叠执行
  - [02-CUDA-Graph.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/02-cuda-execution/02-CUDA-Graph.md) — CUDA Graph 原理与使用限制
  - [03-Piecewise-CUDA-Graph.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/02-cuda-execution/03-Piecewise-CUDA-Graph.md) — vLLM V1 的 Piecewise CUDA Graph
- **`03-pytorch-runtime/`** — **讲什么**：PyTorch 显存池分配与碎片治理（Caching Allocator），以及 `torch.compile` 图捕获与算子融合。
  - [README.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/03-pytorch-runtime/README.md)
  - [01-PyTorch-Caching-Allocator.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/03-pytorch-runtime/01-PyTorch-Caching-Allocator.md) — PyTorch Caching Allocator 与显存碎片
  - [02-Torch-Compile-and-Fusion.md](02-LLM-and-GPU-Systems/02-gpu-and-runtime/03-pytorch-runtime/02-Torch-Compile-and-Fusion.md) — `torch.compile` 与算子融合

### 2.3 `03-kernels-and-quant/` — 算子、低精度与投机采样（10 篇）
入口：[03-kernels-and-quant/README.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/README.md)

- **`01-attention-kernels/`** — **讲什么**：四大核心注意力算子思想演进——Online Softmax、FlashAttention 分块 IO 优化、PagedAttention 分页寻址与 FlashDecoding 长序列 Split-KV。
  - [README.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/01-attention-kernels/README.md)
  - [00-Online-Softmax.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/01-attention-kernels/00-Online-Softmax.md) — Online Softmax 与分块归约
  - [01-FlashAttention.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/01-attention-kernels/01-FlashAttention.md) — FlashAttention 分块计算与 IO 优化
  - [02-PagedAttention.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/01-attention-kernels/02-PagedAttention.md) — PagedAttention 内核访存与寻址
  - [03-FlashDecoding.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/01-attention-kernels/03-FlashDecoding.md) — FlashDecoding（长上下文 Split-KV 并行）
- **`02-triton-basics/`** — **讲什么**：Triton 块级编程模型、访存指针抽象，以及 Fused Softmax / RMSNorm 轻量手写思路。
  - [README.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/02-triton-basics/README.md)
  - [01-Triton-Programming-Model.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/02-triton-basics/01-Triton-Programming-Model.md) — Triton 编程模型与访存抽象
  - [02-Fused-Softmax-and-RMSNorm.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/02-triton-basics/02-Fused-Softmax-and-RMSNorm.md) — Fused Softmax 与 RMSNorm 实战思路
- **`03-quantization/`** — **讲什么**：推理工程视角的低精度量化收益测算，覆盖 W4A16、FP8 权重及 FP8 KV Cache 在 Prefill/Decode 阶段的带宽与算力权衡。
  - [README.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/03-quantization/README.md)
  - [01-Weight-Quant-W4A16-and-FP8.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/03-quantization/01-Weight-Quant-W4A16-and-FP8.md) — 权重量化：W4A16 与 FP8
  - [02-FP8-KV-Cache-Math.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/03-quantization/02-FP8-KV-Cache-Math.md) — FP8 KV Cache 收益与权衡
- **`04-speculative-decoding/`** — **讲什么**：投机采样无损验证证明，以及从独立 Draft 模型到 EAGLE 与 DeepSeek MTP 的演进。
  - [README.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/04-speculative-decoding/README.md)
  - [01-Speculative-Decoding.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/04-speculative-decoding/01-Speculative-Decoding.md) — 投机采样原理与无损证明
  - [02-MTP-and-EAGLE.md](02-LLM-and-GPU-Systems/03-kernels-and-quant/04-speculative-decoding/02-MTP-and-EAGLE.md) — 从独立小模型到 EAGLE 与 DeepSeek MTP

### 2.4 `04-profiling-and-benchmark/` — 性能剖析与压测（4 篇）
入口：[04-profiling-and-benchmark/README.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/README.md)

- **`01-profiling-tools/`** — **讲什么**：真机性能诊断工具链实战，读懂 `nsys` Timeline 与 PyTorch Profiler / Chrome Trace，定位调度气泡、访存瓶颈与通信等待。
  - [README.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/01-profiling-tools/README.md)
  - [01-Nsight-Systems-Timeline.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/01-profiling-tools/01-Nsight-Systems-Timeline.md) — Nsight Systems（`nsys`）Timeline 读图
  - [02-PyTorch-Profiler-and-Kineto.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/01-profiling-tools/02-PyTorch-Profiler-and-Kineto.md) — PyTorch Profiler 与 Chrome Trace
- **`02-benchmark-methodology/`** — **讲什么**：推理服务压测的 SLO 指标体系、泊松到达流量建模，以及常见 Benchmark 失真陷阱避坑。
  - [README.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/02-benchmark-methodology/README.md)
  - [01-Metrics-and-Traffic-Models.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/02-benchmark-methodology/01-Metrics-and-Traffic-Models.md) — 核心 SLO 指标与流量建模
  - [02-Benchmark-Pitfalls.md](02-LLM-and-GPU-Systems/04-profiling-and-benchmark/02-benchmark-methodology/02-Benchmark-Pitfalls.md) — 推理 Benchmark 常见失真与避坑

---

## 三、`03-Inference-Engines/` — 推理引擎核心层（41 篇）

> **定位**：由通用引擎核心机制过渡到工业级 vLLM V1 源码精读，打通单机请求接入、调度、KV 显存管理、模型执行与异步重叠全链路。
> 入口：[03-Inference-Engines/README.md](03-Inference-Engines/README.md)

### 3.1 `core-mechanisms/` — 推理引擎五大通用核心机制（5 篇）
> **讲什么**：抽离具体框架代码，用手工推演与协作关系讲清推理引擎的五项基石机制。

- [README.md](03-Inference-Engines/core-mechanisms/README.md)
- [01-Scheduler.md](03-Inference-Engines/core-mechanisms/01-Scheduler.md) — Scheduler 调度主循环
- [02-Continuous-Batching.md](03-Inference-Engines/core-mechanisms/02-Continuous-Batching.md) — Continuous Batching 连续批处理
- [03-Paged-KV-Cache.md](03-Inference-Engines/core-mechanisms/03-Paged-KV-Cache.md) — Paged KV Cache 分页管理
- [04-Prefix-Cache.md](03-Inference-Engines/core-mechanisms/04-Prefix-Cache.md) — Prefix Cache 前缀复用
- [05-Chunked-Prefill.md](03-Inference-Engines/core-mechanisms/05-Chunked-Prefill.md) — Chunked Prefill 分块预填充

### 3.2 `vllm-v1/` — vLLM V1 源码分层精读（36 篇，含 `00` 纵览 + `01`–`07` 七章）
入口：[vllm-v1/README.md](03-Inference-Engines/vllm-v1/README.md) · [00-Overview.md](03-Inference-Engines/vllm-v1/00-Overview.md)（源码纵览）

- **`01-Inference-Entry/`** — **讲什么**：离线 `LLM` 门面初始化、Prompt 渲染与分词校验、`LLMEngine` 边界及 `OutputProcessor` 增量解码与停止串处理（6 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Overview.md)
  - `Core-Modules/`：
    - [01-LLM-and-Offline-Flow.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/01-LLM-and-Offline-Flow.md) — LLM 初始化与离线推理编排
    - [02-Renderer-and-EngineInput.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/02-Renderer-and-EngineInput.md) — Renderer 与输入表示
    - [03-InputProcessor-and-EngineCoreRequest.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/03-InputProcessor-and-EngineCoreRequest.md) — InputProcessor 与请求构造
    - [04-LLMEngine-and-Core-Boundary.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/04-LLMEngine-and-Core-Boundary.md) — LLMEngine 与核心边界
    - [05-OutputProcessor-and-Detokenization.md](03-Inference-Engines/vllm-v1/01-Inference-Entry/Core-Modules/05-OutputProcessor-and-Detokenization.md) — 输出处理与文本还原
- **`02-Engine-Core/`** — **讲什么**：`EngineCore` 组件装配顺序、请求接纳、同步 `step` 闭环、ZMQ 客户端/多进程循环（`InprocClient` / `SyncMPClient` / `EngineCoreProc`）及双队列取消机制（6 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/02-Engine-Core/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Overview.md)
  - `Core-Modules/`：
    - [01-EngineCore-and-Initialization.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/01-EngineCore-and-Initialization.md) — EngineCore 与初始化
    - [02-Request-and-Admission.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/02-Request-and-Admission.md) — Request 与请求接收
    - [03-Step-and-Execution-Loop.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/03-Step-and-Execution-Loop.md) — Step 与执行闭环
    - [04-Core-Client-and-Process-Loop.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/04-Core-Client-and-Process-Loop.md) — 核心客户端与进程循环
    - [05-Completion-and-Abort.md](03-Inference-Engines/vllm-v1/02-Engine-Core/Core-Modules/05-Completion-and-Abort.md) — 完成与取消的核心交接
- **`03-Scheduler/`** — **讲什么**：`Request` 状态机与双索引队列、Token Budget 与 Chunked Prefill 预算裁剪、WAITING 接纳、KV 不足抢占重算，以及逐 token 判停与退场（6 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/03-Scheduler/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/03-Scheduler/Overview.md)
  - `Core-Modules/`：
    - [01-Request-and-Queues.md](03-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/01-Request-and-Queues.md) — Request 与调度队列
    - [02-Token-Budget-and-Running-Schedule.md](03-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/02-Token-Budget-and-Running-Schedule.md) — Token 进度与 RUNNING 请求预算
    - [03-Waiting-Admission-and-Continuous-Batching.md](03-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/03-Waiting-Admission-and-Continuous-Batching.md) — WAITING 接纳与连续批处理
    - [04-KV-Constraints-and-Preemption.md](03-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/04-KV-Constraints-and-Preemption.md) — KV 接口约束、抢占选择与恢复
    - [05-Result-and-Completion.md](03-Inference-Engines/vllm-v1/03-Scheduler/Core-Modules/05-Result-and-Completion.md) — 结果更新、判停与请求退场
- **`04-KV-Cache-Management/`** — **讲什么**：`KVCacheSpec → Group → Config` 容量规划、`BlockPool` 双向空闲队列与引用计数、请求块账本、链式前缀哈希复用与 LRU 淘汰及安全回收（6 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Overview.md)
  - `Core-Modules/`：
    - [01-Spec-Groups-and-Capacity.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/01-Spec-Groups-and-Capacity.md) — 规格、分组与容量
    - [02-Block-Pool-and-References.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/02-Block-Pool-and-References.md) — 块池与引用计数
    - [03-Allocation-and-Request-Blocks.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/03-Allocation-and-Request-Blocks.md) — 请求块与增量分配
    - [04-Prefix-Cache-and-Eviction.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/04-Prefix-Cache-and-Eviction.md) — 前缀缓存与淘汰
    - [05-Release-and-Block-Ledger.md](03-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/05-Release-and-Block-Ledger.md) — 释放与块账本
- **`05-Model-and-Weight-Loading/`** — **讲什么**：Worker 设备与模型构造、`safetensors` 流式权重加载与 QKV/GateUp 融合映射、上限 `profile_run` 显存探测、`int8` 物理 KV 缓冲绑定与冷启动预热（6 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Overview.md)
  - `Core-Modules/`：
    - [01-Worker-and-Model-Construction.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/01-Worker-and-Model-Construction.md) — Worker 与模型构造
    - [02-Weight-Files-and-Loading.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/02-Weight-Files-and-Loading.md) — 权重文件与加载流程
    - [03-Weight-Mapping-and-Postprocessing.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/03-Weight-Mapping-and-Postprocessing.md) — 权重映射与后处理
    - [04-Memory-Profiling-and-KV-Initialization.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/04-Memory-Profiling-and-KV-Initialization.md) — 显存探测与 KV 张量初始化
    - [05-Eager-Warmup-and-Readiness.md](03-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/05-Eager-Warmup-and-Readiness.md) — 基础预热与就绪检查
- **`06-Model-Execution/`** — **讲什么**：Worker 侧 `InputBatch` Persistent Batch 差量维护与 `condense()`、`CpuGpuBuffer` 异步 H2D、GPU Triton `slot_mapping` 计算、`ForwardContext` 上下文注入，以及 `execute_model`/`sample_tokens` 两阶段协议与同步点（3 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/06-Model-Execution/README.md) · [Overview.md](03-Inference-Engines/vllm-v1/06-Model-Execution/Overview.md)
  - `Core-Modules/`：
    - [01-Persistent-Batch-and-Input-Preparation.md](03-Inference-Engines/vllm-v1/06-Model-Execution/Core-Modules/01-Persistent-Batch-and-Input-Preparation.md) — Persistent Batch 与输入张量准备
    - [02-Forward-Context-and-Two-Phase-Sampling.md](03-Inference-Engines/vllm-v1/06-Model-Execution/Core-Modules/02-Forward-Context-and-Two-Phase-Sampling.md) — ForwardContext 与两阶段采样交接
- **`07-Runtime-Optimizations/`** — **讲什么**：vLLM V1 消除 CPU 调度气泡的核心异步机制——`batch_queue` 多批在途配对结算与 `AsyncScheduler` 输出占位（2 篇）。
  - [README.md](03-Inference-Engines/vllm-v1/07-Runtime-Optimizations/README.md)
  - `Core-Modules/`：
    - [01-Batch-Queue.md](03-Inference-Engines/vllm-v1/07-Runtime-Optimizations/Core-Modules/01-Batch-Queue.md) — Batch Queue 与多批在途
    - [02-Async-Scheduling.md](03-Inference-Engines/vllm-v1/07-Runtime-Optimizations/Core-Modules/02-Async-Scheduling.md) — 异步调度与输出占位

---

## 四、`04-Distributed-and-Networking/` — 分布式与集群网络层（待整理）

> **定位**：聚焦多机多卡大模型推理的并行通信、RDMA 智算网络、PD 分离与集群路由。
> 入口：[04-Distributed-and-Networking/README.md](04-Distributed-and-Networking/README.md)

当前文件：
- [README.md](04-Distributed-and-Networking/README.md)

规划子目录结构（按「计算切分 → 集合通信 → 底层网络 → 集群调度」四层推进）：
- **`01-parallelism/`（规划中）** — 讲什么：TP / DP / PP / CP / EP 并行原理、大规模 MoE 的 DP Attention + EP FFN 范式、EPLB 专家负载均衡与通信量手算公式。
- **`02-collective-and-moe-comm/`（规划中）** — 讲什么：All-Reduce / All-Gather / Reduce-Scatter / All-to-All 算法拓扑（Ring / Tree / NVLS）、NCCL 与 `nccl-tests`，以及 DeepEP 与 Dual-Batch Overlap。
- **`03-rdma-and-ai-networking/`（规划中）** — 讲什么：机内 NVLink/NVSwitch vs 机间 IB/RoCEv2、GPUDirect RDMA 数据路径与 Verbs、RoCEv2 无损流控（PFC / ECN / DCQCN / QoS 限流）与 `perftest`。
- **`04-pd-disaggregation-and-serving/`（规划中）** — 讲什么：Prefill/Decode 分离架构、逐层流水线 KV 传输、KV 传输引擎（vLLM `KVConnector` / LMCache / NIXL / Mooncake / UCX）、集群路由（llm-d / NVIDIA Dynamo / SGLang Router）与 Goodput/SLO 评测。

---

## 五、`05-Labs/` — 实操实验与代码练习（待整理）

> **定位**：存放与 `01`–`04` 理论和源码笔记配套的可编译/可运行代码、手撕单测、轻量 Triton/CUDA 算子与压测脚本。
> 入口：[05-Labs/README.md](05-Labs/README.md)

当前文件：
- [README.md](05-Labs/README.md)

---

## 六、`repos/` — 本地只读源码快照

> **定位**：供 `03-Inference-Engines/` 源码精读笔记进行精确文件路径与行号跳转的只读快照，不作为项目开发目录修改。

- [`repos/vllm/`](repos/vllm/) — vLLM 源码快照（对应 `03-Inference-Engines/vllm-v1/` 的全部源码链接）
- [`repos/nano-vllm/`](repos/nano-vllm/) — 最小推理引擎源码快照（供快速对照参考）
