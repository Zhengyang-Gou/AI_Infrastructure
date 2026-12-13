---
module: 05-Distributed-and-PD-Serving
submodule: 04-pd-disaggregation-and-serving
topic: 04-pd-disaggregation-and-serving
done: false
---

# 00 · PD 分离架构总览：为什么拆分、如何传 KV 与集群路由全景

> **这一篇学完要搞懂：** 为什么单机 Chunked Prefill 无法根治大规模集群的 P/D 冲突、PD 分离（Prefill–Decode Disaggregation）的整体架构与 xPyD 配比逻辑、Push vs Pull 与逐层流水线 KV 传输，以及 **NIXL / Mooncake / LMCache / llm-d / Dynamo / vLLM `KVConnector`** 各自站在哪一层。

## 1. 先看一个具体问题

即使单机开了 **Chunked Prefill**，在大规模集群里把 Prefill 和 Decode 混部在同一批机器（Colocated）上依然撞上两堵死墙：
1. **硬件与并行度诉求截然相反**：
   - **Prefill（Compute Bound）**：追求低 TTFT，更喜欢**小 Batch、高算力、较小并行度**（避免过大的多卡通信开销）；
   - **Decode（Memory Bound）**：追求高吞吐与稳 TPOT，需要**超大 Batch、极高 HBM 总容量与大 EP（如 DP Attention + 大 EP FFN）**；混在一起只能被迫妥协成同一套并行切分，两边都吃亏！
2. **SLO 强耦合与尾延迟干扰**：哪怕切了块，突发长 Prompt 潮汐依然会抢占 Decode 的计算周期与显存块，导致在线 P99 ITL 剧烈抖动。

**解法（PD 分离）**：把集群拆成物理独立的 **Prefill 节点池（xP）** 与 **Decode 节点池（yD）**，各用各的最优并行策略与硬件配置，中间通过 **高速 RDMA / NVLink 跨节点零拷贝传递 KV Cache**！

## 2. PD 分离集群全景架构

```text
                       用户请求 (Prompt)
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  集群感知路由网关（SGLang Router / llm-d / NVIDIA Dynamo）               │
│   ├─ 订阅 KV Cache Events（知晓哪台节点缓存了哪个前缀块）                 │
│   └─ 综合 前缀命中率 + 队列/显存负载 + EP 均衡 → 选定最优 (P 节点, D 节点) │
└───────────────────┬─────────────────────────────────┬───────────────────┘
                    │ 1. 发 Prompt 给 P 节点           │ 3. 通知 D 节点接管解码
                    ▼                                 ▼
     ┌────────────────────────────┐    ┌────────────────────────────────┐
     │  Prefill 池（xP 节点）      │    │  Decode 池（yD 节点）           │
     │  · 小 TP / 高算力配置       │    │  · 大 Batch / DP Attention+大EP │
     │  · 算完 Prompt + 首 Token   │    │  · 接收 KV 后连续 Decode 输出   │
     └─────────────┬──────────────┘    └───────────────▲────────────────┘
                   │  2. 跨节点零拷贝传 KV（GPUDirect RDMA / NVLink）
                   └───────▶ [ KV 传输引擎 / 存储池 ] ──┘
                    vLLM KVConnector 抽象层 → NIXL / Mooncake / UCX / LMCache
```

## 3. 四大核心系统设计维度

### 3.1 xPyD 节点配比与弹性扩缩容
Prefill 和 Decode 的算力消耗比例完全取决于**业务的输入/输出长度比（ISL / OSL）**：
- **长输入、短输出**（RAG 检索问答、长文档摘要，如 `ISL=16K, OSL=200`）：Prefill 吃掉绝大多数算力 → 需要 **重 P 轻 D（如 3P1D、4P1D）**；
- **短输入、超长输出**（DeepSeek-R1 深度思考 CoT、代码生成，如 `ISL=512, OSL=8K`）：Decode 长时间霸占 KV 显存 → 需要 **轻 P 重 D（如 1P3D、1P4D）**；
- **成本红利**：P 节点可配高算力卡，D 节点可配大显存高带宽卡（甚至混部旧一代卡），按流量潮汐独立扩缩容。

### 3.2 KV 传输握手：Push vs Pull & 逐层流水线（Layer-wise Transfer）
1. **Push 模式（P 主动推）** vs **Pull 模式（D 主动拉）**：
   - **Push**：P 节点算完立刻推给目标 D 节点，传输启动快，但若 D 节点此刻显存爆满容易触发背压阻塞 P 节点；
   - **Pull（工业主流，如 Mooncake / NIXL + vLLM `KVConnector`）**：P 节点算完先将 KV 暂存本地（或注册进远端 KV 池）并通知 D；**由 D 节点调度器确认本地空闲物理块已分配就绪后，再发起 RDMA Read 单边拉取**，彻底避免压垮 D 节点显存（同时引出“异步拉取占块防死锁”与“延迟释放栅栏”问题，见下一篇 `01-KVConnector`）。
2. **逐层流水线传输（Layer-wise KV Transfer）**：
   - 传统整请求传完才走：必须等 P 节点跑完所有 60–80 层 Transformer 再一次性把几百 MB KV 发过网卡，白白拉长 TTFT；
   - **逐层流水线**：P 节点刚算完第 `0` 层 KV，立刻通过后台 Copy/RDMA 流发出第 `0` 层 KV，同时 GPU 马不停蹄算第 `1` 层——**把跨机 RDMA 传输时间几乎完全藏进 Prefill 计算时间里！**

### 3.3 KV 传输与多级卸载生态分工

| 组件 | 所在层级 | 核心定位 |
| :--- | :--- | :--- |
| **vLLM `KVConnector`** | 引擎调度/执行抽象接口 | 将外部 KV 传输/存储协议与 vLLM 调度状态机解耦（不绑定具体传输库） |
| **NIXL（NVIDIA）** | 底层异构数据传输库 | 统一封装 GPUDirect RDMA、NVLink、Host DRAM 与 NVMe 的非阻塞点对点传输 |
| **Mooncake Transfer Engine** | 分布式 KV 池化与传输引擎 | Kimi 提出，以 KVCache 为中心的跨机 DRAM/SSD/HBM 池化，主打 RDMA 批量聚合与零拷贝 |
| **LMCache** | 多级 KV 卸载与跨机共享中间件 | 负责把 Prefix KV 从 HBM 卸载到 Host DRAM / 本地盘 / 远端集群池供跨节点复用 |
| **UCX** | 通用 HPC 通信抽象层 | 自动选择共享内存、NVLink 或 IB/RoCEv2 RDMA 通路 |

### 3.4 集群级感知路由（为什么不能用传统 Nginx 轮询？）
传统负载均衡（Round-Robin / Least-Connections）对大模型推理是灾难——它会把连续多轮对话打散到不同节点，让 **Prefix Cache 命中率归零**！现代推理路由网关（**SGLang Router、llm-d、NVIDIA Dynamo**）必须同时感知三类实时状态：
1. **Cache-Aware（前缀缓存感知）**：订阅引擎推送的 **KV Cache Events**，把带相同 System Prompt / 历史前缀的请求路由到已缓存该前缀的节点；
2. **Load-Aware（队列与显存水位感知）**：当缓存命中节点已经过载排队时，动态溢出到空闲节点，在“省 Prefill 算力”和“防热点排队爆炸”之间做折中；
3. **EP / DP 感知**：配合大规模 MoE 与多 DP Rank 均衡（如 DP Prefill Balancing），防止个别 Rank 拖慢整组同步步调。

---

## 4. 从架构落到源码：本专题阅读路线

看清这张集群全景后，接下来 3 篇源码精读分别把上述架构在 **vLLM V1 调度与事件层** 的真实工程落地彻底拆透：

1. [01 · KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md)：进入 `scheduler.py`，看清异步拉取占块、防死锁预留、坏块重算与 `defer_block_free` 栅栏。
2. [02 · DP Prefill Balancing](02-DP-Prefill-Balancing.md)：看清多 DP Rank 协同（尤其是 MoE DP+EP）时如何对齐 Prefill/Decode 步调、避免跨卡锁步空等。
3. [03 · KV Cache Events 与集群感知路由协同](03-KV-Cache-Events-and-Aware-Routing.md)：看清引擎如何将块增删事件经 ZMQ 实时推送给上层 Router 实现精准 Cache-Aware 路由。

## 5. 合上笔记自测

- [ ] 既然单机已经有 Chunked Prefill，为什么超大规模推理集群还要做物理上的 PD 分离？
- [ ] 在 PD 分离里，**逐层流水线 KV 传输（Layer-wise Transfer）** 是如何把跨机 RDMA 传输耗时从 TTFT 中隐藏掉的？
- [ ] 为什么现代推理集群路由不能用简单的 Round-Robin 轮询，而需要引擎主动上报 **KV Cache Events**？

> [!note]- 参考答案
>
> 1. **彻底解耦硬件选型、并行切分策略与 SLO 干扰**：Chunked Prefill 只能在单套并行拓扑下做时间片妥协；PD 分离让 Prefill 节点（小 TP、高算力、追 TTFT）与 Decode 节点（大 Batch、DP+EP、大显存、追吞吐与稳 ITL）各自按最优配置部署并独立按 ISL/OSL 潮汐扩缩容。
>
> 2. **用后续层的计算时间掩盖前面层的 RDMA 传输时间**：P 节点无需等 80 层全部算完才发 KV，每算完第 $l$ 层就立刻在后台异步发起该层 KV 的 RDMA 发送，与 GPU 计算第 $l+1 \dots L$ 层完全并行重叠，最终只需等待最后 1 层的极短传输尾延迟。
>
> 3. **最大化全局 Prefix Cache 命中率同时避开单点热点**：Round-Robin 会把共享长前缀（如多轮 Agent 对话、固定 RAG 文档）打散到不同节点，迫使每台机器重复重算 Prefill；订阅引擎的 KV Cache Events 后，Router 能在路由决策时实时知道哪台节点存有对应前缀块，并在缓存收益与排队负载间做最优权衡。

[返回专题目录](README.md) · [下一篇：KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md)
