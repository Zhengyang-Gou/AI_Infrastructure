# 02 · Infra 高频手撕

沉淀推理引擎与服务端基础设施高频手撕数据结构，按 5 类核心场景拆分，每篇聚焦单一数据结构 + 手推步骤 + 极简代码。

## 目录索引

| 子目录 | 对应推理引擎场景 | 篇数 |
| :--- | :--- | :--- |
| [01 · 缓存淘汰（LRU / LFU）](01-cache/README.md) | vLLM Prefix Cache / Block Pool 驱逐策略 | 2 篇 |
| [02 · 基数树（Radix Tree）](02-radix-tree/README.md) | SGLang `RadixAttention` 前缀匹配、分裂与引用计数淘汰 | 2 篇 |
| [03 · 调度队列与环形缓冲](03-queues-and-schedulers/README.md) | 请求排队、无锁异步调度流水线、SLO 优先级调度 | 3 篇 |
| [04 · 限流算法](04-rate-limiting/README.md) | 推理网关 TPM/RPM 流控与网络发包 Pacing | 2 篇 |
| [05 · 内存池与对象池](05-memory-pool/README.md) | FreeList 固定块分配、Placement New 与 vLLM `BlockPool` | 2 篇 |

---

[上一节：01 · Python 与 C++ 运行时](../01-python-and-cpp/README.md) · [返回 01 · Foundations](../README.md) · [下一节：03 · 操作系统与工程环境](../03-os-and-env/README.md)
