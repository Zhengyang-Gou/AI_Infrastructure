# 05 · Distributed & PD Serving（分布式并行、通信与 PD 分离）

本模块聚焦多机多卡大模型推理的**分布式并行范式、集合通信与 MoE 通信库、RDMA 智算网络，以及 PD 分离、跨节点 KV 零拷贝传输与集群路由**。当前已按四层建立规划占位目录：

## 目录索引

| 子模块 | 核心知识点 | 状态 |
| :--- | :--- | :--- |
| [01 · 分布式并行范式](01-parallelism/README.md) | TP / EP / PP / DP / CP（RingAttention）/ SP、DP Attention + EP FFN、EPLB 负载均衡与通信量推导 | 待补充（占位） |
| [02 · 集合通信与 MoE 通信库](02-collective-and-moe-comm/README.md) | AllReduce / AllGather / ReduceScatter / All-to-All、NCCL / RCCL、DeepEP、NVSHMEM 与计算通信 Overlap | 待补充（占位） |
| [03 · RDMA 与智算网络](03-rdma-and-ai-networking/README.md) | NVLink / NVSwitch vs IB / RoCEv2、GPUDirect RDMA、Verbs、PFC / ECN / DCQCN 与 `perftest` | 待补充（占位） |
| [04 · PD 分离、KV 传输与集群路由](04-pd-disaggregation-and-serving/README.md) | PD 分离全景架构、调度器状态机（`KVConnector`）、DP Prefill Balancing、KV Cache Events 推流、NIXL / UCX / Mooncake、SGLang Router / llm-d / Dynamo | 已有 4 篇（总览 + 引擎调度与事件流） |

---

[上一模块：04 · Inference Engines](../04-Inference-Engines/README.md) · [下一模块：06 · Profiling & Benchmarking](../06-Profiling-and-Benchmarking/README.md) · [项目架构文档](../ai_infra.md)
