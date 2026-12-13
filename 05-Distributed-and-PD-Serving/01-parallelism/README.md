# 01 · 分布式并行范式（待补充）

> 占位目录：系统拆解多卡与多机推理下的各类并行切分策略、通信原语及适用边界。

## 规划方向

- TP（Tensor Parallelism）与 AllReduce / ReduceScatter + AllGather 通信开销手算
- PP（Pipeline Parallelism）与 Bubble 治理
- DP（Data Parallelism）与大规模 MoE 场景下的 DP Attention + EP（Expert Parallelism）FFN、EPLB 专家负载均衡
- 超长上下文并行：CP（Context Parallelism / RingAttention）与 SP（Sequence Parallelism）

---

[返回 05 · Distributed & PD Serving](../README.md) · [下一节：02 · 集合通信与 MoE 通信库](../02-collective-and-moe-comm/README.md)
