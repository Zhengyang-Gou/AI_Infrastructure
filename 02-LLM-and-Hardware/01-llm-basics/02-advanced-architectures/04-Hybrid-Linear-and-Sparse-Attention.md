---
module: 02-LLM-and-Hardware
submodule: 01-llm-basics
topic: 02-advanced-architectures
done: true
---

# 04 · 混合架构与稀疏/线性注意力（SWA / Mamba / Linear Attention / DSA）

> **这一篇学完要搞懂：** 当上下文拉长到 128K～1M 时，GQA 和 MLA 依然挡不住 $O(S^2)$ Prefill 算力与 $O(T)$ 线性膨胀的 KV 访存——现代大模型如何通过 **SWA 滑窗交错、线性注意力/SSM 混合架构、原生稀疏注意力（NSA / DSA）** 破局，以及它们给推理引擎（KV 显存管理、Prefix Cache、投机采样回滚）带来了哪些全新工程挑战。

## 1. 先看一个具体问题

哪怕用了 GQA 或 MLA 把单个 Token 的 KV 压小了十几倍，**标准 Full Attention 的 asymptotic 复杂度并没有变**：
- **Prefill 算力仍是 $O(S^2)$**：100 万 Token 的超长代码库/日志输入，光 Attention 矩阵乘就要吃掉惊人算力；
- **Decode 显存与带宽仍是 $O(T)$**：上下文越长，KV Cache 占显存越大、每生成一个新 Token 都要把全部历史 KV 从 HBM 读一遍。

2025–2026 年主流大模型围绕「**如何把复杂度从 $O(S^2)/O(T)$ 降下来，同时不丢长距离精确检索能力**」演化出三条核心架构路线。

## 2. 三条破局路线与核心机制

### 2.1 交错滑窗注意力（Sliding Window Attention + Full Attention）

- **机制**：大部分层只做**局部滑窗注意力（SWA）**，每个 Token 仅关注最近 $W$ 个历史位置（如 $W = 4096$）；每隔若干层插 1 层 **Full Attention**（例如 Gemma 3 的 `5:1`、Llama 4 的局部 RoPE + 全局 NoPE 交错），靠全局层完成跨段落远距信息汇总。
- **推理红利**：SWA 层的 KV Cache 长度**封顶于窗口 $W$**，超过 $W$ 的旧物理块在推理期可以直接释放/循环复用，显存与 Decode 带宽均从 $O(T)$ 降为 $O(W)$。

### 2.2 线性注意力与 SSM 混合架构（Mamba2 / Gated DeltaNet / Hybrid Transformer）

代表模型：Jamba、Nemotron-H、MiniMax-01（Lightning Attention）、Qwen3-Next（Gated DeltaNet + Full Attention）。

- **核心直觉**：把 Softmax 去掉或线性化，利用矩阵乘法结合律，把“存全部历史 $K, V$ 再逐一匹配”改写成**固定大小的状态矩阵 $S_t \in \mathbb{R}^{d_k \times d_v}$ 的递推更新**：
  $$\text{状态更新：} S_t = \alpha_t S_{t-1} + k_t v_t^T \qquad (\text{DeltaNet 增加擦写项：} S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^T k_t)^T)$$
  $$\text{输出计算：} o_t = S_t^T q_t$$
- **双模式执行（为什么训练/Prefill 快、Decode 更省）**：
  - **Prefill（Chunkwise 并行模式）**：把长序列切成固定块（如 64～256 Token），块内转成高效矩阵乘（吃满 Tensor Core），块间传递固定大小状态 $S$，总计算量仅 **$O(S)$ 线性增长**；
  - **Decode（Recurrent 递推模式）**：每步只需读写 1 个**固定大小 $O(1)$ 的 Recurrent State $S_t$**，显存占用和单步访存量**与上下文长度 $T$ 完全无关**！
- **为什么工业界做“混合架构（Hybrid）”而不是纯线性/纯 SSM？**
  - 把 100K Token 全部压缩进固定大小的矩阵 $S_t$ 本质是有损压缩，模型在“大海捞针（精确复制一段 UUID/代码行）”等精准召回任务上明显弱于 Full Attention；
  - 因此工程上普遍采用 **3:1 或 7:1 混合层比例**（如每 3 层 Linear Attention / Mamba 配 1 层 Full Attention）：用极少数 Full Attention 层保住精确检索上限，用绝大多数线性层砍掉 75%～85% 的 KV Cache 显存与访存。

### 2.3 原生硬件友好稀疏注意力（NSA / DeepSeek Sparse Attention, DSA）

代表架构：DeepSeek NSA / DSA（DeepSeek-V3.2-Exp 等超长上下文模型）。

- **与早期推理期压缩（H2O / StreamingLLM）的本质区别**：早期方法在推理时事后丢弃历史 KV，训练与推理分布不一致、容易掉点；**原生稀疏注意力**在预训练阶段就端到端学习“该看哪些块”，且**严格按块（Block / Page）粒度跳过**，天然对齐 GPU Tensor Core 与 Paged KV Cache。
- **典型两级工作流**：
  ```text
  当前 Query q_t ──▶ 轻量索引器 (Lightning Indexer / 粗粒度块压缩打分)
                         │ 挑出相关性最高的 Top-k 个历史 KV Block (例如 128K 里只看 2K)
                         ▼
                  仅加载被选中的稀疏 KV Block (+ 最近局部滑窗块) ──▶ Sparse FlashAttention / FlashMLA
  ```
- **推理红利**：
  - Prefill 算力从 $O(S^2)$ 降到 $O(S \cdot k_{\text{sel}})$；
  - **Decode 显存仍需存全量历史 KV（或分层卸载到 Host/SSD），但单步 HBM 实际读取量从 $O(T)$ 暴降到 $O(k_{\text{sel}})$**，彻底打破超长上下文 Decode 的带宽墙！

## 3. 给推理引擎（vLLM V1 / SGLang）带来的 3 个全新工程难题

混合与线性架构省下了巨量显存，却让推理引擎的底层抽象彻底重构（也是现代推理引擎源码的高频考点）：

1. **异构混合显存管理（`KVCacheGroup` 与字节级统一池）**：
   - 同一个模型里同时存在 **Full Attention（Paged KV Block）**、**SWA（长度封顶 $W$、旧块滑动回收）** 和 **Mamba / Gated DeltaNet（固定槽位 Recurrent State，不随序列长增加块）**；
   - 引擎不能再假设“所有层都是同一套 `(2, num_blocks, block_size, n_kv, d)` 张量”。以 vLLM V1 为例，必须按层类型划分多个 **`KVCacheGroup`** 各自管理分配与回收周期，底层则统一申请 `int8` 大块连续显存再按各层布局 `.view()` 切片（见 [vLLM V1 显存剖析与 KV 初始化](../../../04-Inference-Engines/vllm-v1/05-Model-and-Weight-Loading/Core-Modules/04-Memory-Profiling-and-KV-Initialization.md)）。
2. **Prefix Cache 复用从“零拷贝共享”变成“状态快照对齐”**：
   - 标准 KV Cache 是**只追加不修改（Append-only）**的：缓存了 1000 Token 的 KV，新请求只命中前 512 Token 时，直接复用前 512 Token 对应的物理块即可；
   - 但 Mamba / Linear Attention 的 Recurrent State 是**原地覆写（In-place Update）**的：算完第 1000 个 Token 后，显存里只剩 $S_{1000}$，中间的 $S_{512}$ 早就没了！
   - **工程解法**：必须在固定步长（例如与 Full Attention 的 Block 边界对齐，每 $B$ 个 Token）额外把中间状态 $S_{kB}$ **拍快照缓存（State Caching / Extra State Blocks）**，或在未命中快照点时做短区间状态重算。
3. **投机采样（Speculative Decoding）与抢占时的状态回滚**：
   - Full Attention 投机采样拒绝草稿 Token 时，只需把逻辑长度指针往前退回几格（原历史 KV 丝毫未动）；
   - 而线性/SSM 层在验证草稿 Token 时如果原地更新了状态 $S_t$，一旦草稿被部分拒绝就**无法从 $S_{t+k}$ 逆推回 $S_t$**，因此验证 Kernel 必须缓存草稿每个位置的中间状态或保留验证前快照，按实际接收长度回填正确状态。

## 4. 现代注意力与序列建模架构全景对比

| 架构路线 | 单请求状态/KV 显存 | Prefill 算力 | Decode 单步 HBM 访存 | Prefix Cache 友好度 | 超长精确检索 | 代表模型 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Attention (GQA)** | $O(T)$（基准） | $O(S^2)$ | $O(T)$ | 极高（任意块共享） | 最强 | Llama-3、Qwen3 |
| **MLA** | $O(T)$（极小常数，~1/57） | $O(S^2)$ | $O(T)$（读潜向量） | 极高 | 极强 | DeepSeek-V3 |
| **SWA 交错** | SWA 层 $O(W)$ + 全局层 $O(T)$ | 局部 $O(SW)$ | SWA 层 $O(W)$ | 需按 `KVCacheGroup` 对齐 | 强（靠全局层） | Gemma 3、Llama 4 |
| **Linear / SSM 混合** | 线性层 **$O(1)$** + 全局层 $O(T)$ | 线性层 **$O(S)$** | 线性层 **$O(1)$** | **难（需块边界状态快照）** | 强（靠少量全局层） | Qwen3-Next、Jamba、Nemotron-H |
| **原生稀疏 (NSA / DSA)** | 存 $O(T)$（可分级卸载） | $O(S \cdot k_{\text{sel}})$ | **$O(k_{\text{sel}})$**（只读热点块） | 高（块粒度对齐） | 极强（端到端训练） | DeepSeek DSA / NSA |

## 5. 合上笔记自测

- [x] 既然 Mamba / Linear Attention 已经把显存和单步 Decode 访存压到了 $O(1)$，为什么工业界主流模型大多采用 **Hybrid 混合架构**（保留一部分 Full Attention 层）而不是全线性层？
- [x] 为什么标准 Full Attention 天然支持任意前缀块的 Prefix Cache 复用和投机采样无痛回滚，而 Mamba / Gated DeltaNet 这类带 Recurrent State 的层却必须额外做「状态快照（Snapshot）」？
- [x] 原生稀疏注意力（如 DeepSeek DSA / NSA）在超长上下文（例如 128K）下，它省下来的到底是“KV Cache 总存储空间”还是“单步 Decode 的 HBM 实际读取带宽”？为什么必须按 Block 粒度做稀疏？
