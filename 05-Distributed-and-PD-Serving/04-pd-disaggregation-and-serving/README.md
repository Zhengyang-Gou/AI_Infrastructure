# 04 · PD 分离、KV 传输与集群路由

> 先从全景架构看清 PD 分离、xPyD 配比、逐层 KV 传输与 NIXL/Mooncake/Router 生态，再深入 vLLM V1 引擎侧的调度状态机、DP 步调对齐与 KV 事件推流。

## 已完成篇目

| 顺序 | 篇目 | 核心聚焦 |
| --- | --- | --- |
| 00 | [PD 分离架构总览](00-PD-Disaggregation-Overview.md) | Colocated 瓶颈、xPyD 配比、Push vs Pull 与逐层流水线传输、NIXL/Mooncake/LMCache 与集群路由全景 |
| 01 | [KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md) | 本地/远端前缀对齐、`load_kv_async` 与防死锁预留、加载失败容错、`defer_block_free` 栅栏 |
| 02 | [DP Prefill Balancing](02-DP-Prefill-Balancing.md) | 跨 DP rank 同频步调对齐、`defer_prefills` 三重门控与高负载饱和自解除 |
| 03 | [KV Cache Events 与集群感知路由协同](03-KV-Cache-Events-and-Aware-Routing.md) | `BlockStored`/`BlockRemoved`/`AllBlocksCleared` 发射链、语义标注与 `ZmqEventPublisher` 回放推流 |

## 后续规划方向

- 跨节点 KV Cache 零拷贝传输引擎源码/机制深挖：NIXL、UCX、Mooncake Transfer Engine、LMCache
- 集群级 KV-aware 路由与服务编排实战对比：SGLang Router、llm-d、NVIDIA Dynamo 与长尾 SLO 治理

---

[上一节：03 · RDMA 与智算网络](../03-rdma-and-ai-networking/README.md) · [返回 05 · Distributed & PD Serving](../README.md)
