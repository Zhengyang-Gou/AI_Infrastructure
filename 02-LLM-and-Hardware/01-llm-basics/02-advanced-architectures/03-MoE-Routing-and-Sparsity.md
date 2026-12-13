---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 02-advanced-architectures
done: true
---

# 03 · MoE 稀疏激活与路由

> **这一篇学完要搞懂：** 为什么 671B 参数的 MoE 模型单次前向计算量只相当于 37B 稠密模型，细粒度/共享专家与硬件感知路由怎么设计，以及 Fused MoE 的执行流程和 Decode 小 Batch 下的显存带宽困境。

## 1. 先看一个具体问题

稠密模型（Dense）每次放大参数量，FLOPs 和延迟都会线性暴涨。**MoE（Mixture of Experts）** 把 Transformer 里的 FFN 层替换成 $E$ 个独立专家（例如 256 个小 FFN），每个 token 只挑得分最高的 **Top-$K$ 个专家（例如 8 个）** 计算——算力省了十几倍，但推理系统的显存、算子形态与多卡通信瓶颈立刻变了形。

## 2. 核心架构演进：细粒度专家 + 共享专家 + 硬件感知路由

```text
Token 隐藏状态 x ──▶ Router 门控 (Linear + Sigmoid/Softmax + Bias) ──▶ 选出 Top-K 专家权重与编号
                                                                           │
                       ┌───────────────┬────────────────────┬──────────────┴───┐
                       ▼               ▼                    ▼                  ▼
                  [共享专家]       [专家 3 激活]        [专家 17 激活]      (其余专家休眠)
                       └───────────────┴────────────────────┘
                                       ▼ 加权求和输出
```

现代 MoE（以 DeepSeek-V3 256 选 8 + 1 共享、Qwen3-MoE 128 选 8 为代表）相比早期 Mixtral（8 选 2）有三大关键工程演进：

1. **细粒度专家（Fine-grained Experts）+ 共享专家（Shared Experts）**：
   - 把原本几个大 FFN 拆成上百个更窄的小专家并提高 Top-$K$，组合自由度暴增、专业化更强；
   - **共享专家**对每个 Token 必算，负责承接通用语法/常识知识，避免多个路由专家重复学同一套知识；在推理系统侧，**共享专家无需等待跨卡路由结果，可以和 All-to-All Dispatch 通信完全并行重叠**。
2. **无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing）**：
   - 传统 MoE 靠训练期加辅助损失（Aux Loss）防“路由塌缩”（所有 Token 都挤进少数热点专家），但强惩罚会伤精度；
   - DeepSeek-V3 改用 **Sigmoid 门控 + 每个专家动态偏置项 $b_i$**（只用来决定 Top-$K$ 选择，不进最终加权系数），推理期天然更均衡；线上若遇流量分布漂移导致个别专家成热点，则由集群层的 **EPLB（专家冗余复制与负载均衡）** 兜底。
3. **节点受限路由（Node-Limited Routing，硬件拓扑感知）**：
   - 在大规模跨机 EP（专家并行）部署中，如果 1 个 Token 激活的 8 个专家随机散落在 8 台不同机器上，跨机 RDMA All-to-All 通信量会直接爆炸；
   - 架构层直接约束每个 Token 最多只发往 **$M$ 个节点**（如 DeepSeek-V3 限制最多跨 4 个节点），把网络通信上限直接写进了算法约束里。

## 3. 推理侧执行流程与两大硬件瓶颈

### 3.1 Fused MoE 的 3 步算子流水线（为什么不能直接循环调 GEMM？）

如果对 Batch 里的每个 Token 逐个按专家编号去算小 FFN，会产生海量的零散小 Kernel Launch 和非连续访存。工业推理引擎（vLLM / SGLang / Triton Fused MoE / CUTLASS Grouped GEMM）统一走三步：

```text
输入 Tokens [N, H] + Top-K 专家索引 [N, K]
  ├─▶ 1. Token Permutation（按 Expert ID 排序重排 + 块对齐 Padding）
  │      把路由到同一个专家的 Token 物理聚到一块连续显存中
  ├─▶ 2. Grouped GEMM（Gate/Up + SwiGLU → Down）
  │      一次 Kernel Launch 并行计算所有活跃专家的矩阵乘（每个专家 M_e 大小不同）
  └─▶ 3. Unpermutation & Weighted Sum（按原顺序还原并乘以门控权重求和）
```

- **块对齐 Padding 开销**：Tensor Core 的矩阵乘要求单个专家的 Token 数按 tile 大小（如 `BLOCK_SIZE_M = 64`）对齐；Decode 小 Batch 时每个活跃专家可能只分到 1～3 个 Token，硬补齐到 64 会造成严重的无效算力与带宽浪费。

### 3.2 两个核心系统特征

1. **显存吃总参数，算力看激活参数**：哪怕每个 token 只激活 5% 的参数，**全部 100% 专家权重都必须常驻显存**——单卡根本塞不下，天然逼出多机多卡的 **EP（专家并行）**。
2. **Decode 小 Batch 下算术强度骤降**：Batch = 32、Top-8 时总共只有 256 个专家次激活，分散落到 256 个专家上，平均每个专家仅分到 **1 个 token**！每次从 HBM 搬一整套专家权重却只算 1 次向量乘（GEMV），比同激活参数量的 Dense 模型严重得多地**访存受限（Memory Bound）**。因此工业界部署大规模 MoE Decode 往往采用 **DP Attention + 大 EP**，把来自几十上百张卡的 Token 汇聚到同一批专家上凑大有效 Batch，拉高 Grouped GEMM 的算术强度（通信实现见 [05 · Distributed & PD Serving](../../../05-Distributed-and-PD-Serving/README.md)）。

## 4. Dense vs MoE 推理特征对比

| 维度 | Dense（稠密模型） | MoE（稀疏专家模型） |
| :--- | :--- | :--- |
| **显存占用** | 取决于总参数 | 取决于**总参数**（非常大，常需多机装下） |
| **单 Token FLOPs** | 取决于总参数 | 仅取决于**激活参数**（极省算力） |
| **核心 FFN 算子** | 规则大 GEMM | **Permutation + Grouped GEMM + Unpermutation** |
| **Decode 小 Batch 瓶颈** | 读 1 份全权重（Memory Bound） | 多专家分散命中，每专家仅 1~数个 Token（**极度 Memory Bound**） |
| **路由负载均衡** | 无 | 热点专家成木桶短板（架构侧 Bias + 系统侧 **EPLB**） |
| **跨卡通信原语** | TP 走 All-Reduce | EP 走 **All-to-All**（Dispatch / Combine） |

## 5. 合上笔记自测

- [x] 为什么 MoE 模型在 Decode 小 Batch 场景下，比同激活参数量的 Dense 模型更容易遭遇显存带宽瓶颈？为什么工业界常配 **DP Attention + 大 EP**？
- [x] DeepSeek 类 MoE 里引入「共享专家（Shared Experts）」和「Node-limited Routing」，在推理系统通信优化上分别带来什么直接好处？
- [x] Fused MoE 算子为什么要先做 Token Permutation（按专家重排聚桶），再跑 Grouped GEMM，最后 Unpermutation？小 Batch 下 tile 对齐 Padding 会带来什么开销？
