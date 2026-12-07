# 04 · Distributed & Networking（分布式与集群网络层）

本模块对应技术栈清单第四部分，聚焦多机多卡大模型推理的**分布式并行范式、集合通信与 MoE 通信库、RDMA 智算网络，以及 PD 分离与集群路由**。当前为待整理模块，后续将按以下方向逐步补充笔记：

## 规划方向

| 主题 | 核心知识点 | 掌握深度 |
| :--- | :--- | :--- |
| 分布式并行范式 | TP / DP / PP / CP / EP、DP Attention + EP FFN、EPLB 负载均衡与通信量推导 | 【手写/熟练】 |
| 集合通信与 MoE 通信库 | All-Reduce / All-Gather / Reduce-Scatter / All-to-All、NCCL、DeepEP 与 Dual-Batch Overlap | 【原理/架构】 |
| RDMA 与智算网络 | NVLink vs IB / RoCEv2、GPUDirect RDMA、Verbs、PFC / ECN / DCQCN 与 `perftest` | 【原理/架构】 |
| PD 分离、KV 传输与集群路由 | Prefill/Decode 分离、NIXL / Mooncake / `KVConnector`、llm-d / Dynamo / SGLang Router、SLO 与 Goodput | 【源码/架构】 |

---

[上一模块：03 · Inference Engines](../03-Inference-Engines/README.md) · [下一模块：05 · Labs](../05-Labs/README.md) · [项目架构文档](../ai_infra.md)
