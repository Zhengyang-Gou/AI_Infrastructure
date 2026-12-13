---
module: 03-Kernels-and-Optimization
submodule: 01-attention-kernels
topic: 01-attention-kernels
done: false
---

# 02 · PagedAttention 内核访存与寻址

> **这一篇学完要搞懂：** 物理 KV Cache 被打散成固定大小的 Block 之后，Attention Kernel 怎么靠 `slot_mapping` 写入新 KV、靠 `block_table` 读取历史 KV，以及 `block_size` 选大选小的底层权衡。

## 1. 先看一个具体问题

引入 Paged KV Cache 消灭外部碎片后，一条长度为 38 的请求散落在物理块 `[P7, P2, P9]` 中（`block_size = 16`）：
- **写入阶段**：当前步刚算完新 Token（位置 38）的 `k_new, v_new`，Kernel 怎么瞬间知道该往整块物理显存池的哪个槽位写？
- **读取阶段**：算 Attention 点积时，逻辑连续的 `0..38` 在物理 HBM 里是跳跃的，Kernel 怎么查表而不把合并访存搞崩？

## 2. 它是怎么工作的？（写看 `slot_mapping`，读看 `block_table`）

### 2.1 写入新 KV：查 `slot_mapping`（O(1) 扁平槽位号）

`GPUModelRunner` 在执行模型前向之前，会为本步每个新 Token 算好一个一维全局槽位编号 `slot_id`（早期实现是在 CPU 算完后异步 H2D，最新 vLLM V1 已将 `block_table` 先异步 H2D，再用 GPU Triton Kernel `_compute_slot_mapping_kernel` 直接在 GPU 上并行算出 `slot_mapping`，详见 [06 · Model Execution](../../04-Inference-Engines/vllm-v1/06-Model-Execution/Core-Modules/01-Persistent-Batch-and-Input-Preparation.md)）：

$$\text{slot\_id} = \text{phys\_block\_id} \times \text{block\_size} + \text{block\_offset}$$

- **手推例子**（`block_size = 16`，新 Token 逻辑位置 `pos = 38`）：
  1. `logical_block = 38 // 16 = 2`，`block_offset = 38 % 16 = 6`；
  2. 查 `block_table[req_id][2]` 得到 `phys_block_id = 9`；
  3. `slot_id = 9 * 16 + 6 = 150` → `reshape_and_cache` Kernel 直接把 `k_new, v_new` 写到物理池的第 `150` 号槽位！

### 2.2 读取历史 KV：查 `block_table`（块内连续合并访存）

```text
物理 KV 池布局 (以典型布局为例): [num_blocks, block_size, num_kv_heads, head_dim]
                                      ▲           ▲
Kernel 外层循环逻辑块 b = 0, 1, 2:      │           │
  phys_id = block_table[req_id][b] ───┘           │
  块内 16 个 token 的 head_dim (128 维) 紧密连续 ──┘  ==> Warp 读块内 KV 保持 100% 合并访存！
```

- 每次只需要在**切换块时（每 16 个 token 一次）**读一次 `block_table[req_id][b]`，查表开销几乎为零。
- **现代演进**：早期 vLLM V0 用独立手写 PagedAttention Kernel；如今 FlashAttention-2/3 与 FlashInfer 都原生接收 `block_table` 参数，**FlashAttention Tiling 与 Paged KV 寻址已合二为一**。

## 3. `block_size` 选型权衡（为什么默认常取 16 或 32？）

| `block_size` | 尾块内部碎片 | `block_table` 体积与跳转频率 | Prefix Cache 复用粒度 |
| :--- | :--- | :--- | :--- |
| **太小（如 1 / 4）** | 几乎为 0 | 极大；频繁跳转破坏向量化读与预取 | 极细，但块哈希管理 CPU 开销爆表 |
| **适中（16 / 32）** | 平均每请求仅浪费半块（8~16 tokens） | 极小，块内连续读满 128B 缓存行 | **平衡最优（vLLM 默认 16）** |
| **太大（如 256）** | 每请求平均浪费 128 tokens 显存 | 最小 | 粒度太粗，短共享前缀无法整块命中 |

> **本仓库源码锚点**：见 [repos/vllm/vllm/v1/attention/ops/paged_attn.py](../../repos/vllm/vllm/v1/attention/ops/paged_attn.py) 与 [repos/vllm/vllm/v1/attention/ops/chunked_prefill_paged_decode.py](../../repos/vllm/vllm/v1/attention/ops/chunked_prefill_paged_decode.py)。

## 4. 合上笔记自测

- [ ] 给定 `block_size = 16`，某请求的 `block_table = [4, 11, 2]`，第 35 号逻辑 Token（从 0 编号）对应的 `slot_id` 是多少？（答：`35 // 16 = 2` → 物理块 `2`，偏移 `3`，`slot_id = 2 * 16 + 3 = 35`）
- [ ] 为什么 PagedAttention 写 KV 用一维 `slot_mapping`，而读历史 KV 用二维 `block_table`？
- [ ] 如果把 `block_size` 从 16 改成 1，除了显存碎片变小外，会对 GPU 访存和 Prefix Cache 造成什么负面影响？
