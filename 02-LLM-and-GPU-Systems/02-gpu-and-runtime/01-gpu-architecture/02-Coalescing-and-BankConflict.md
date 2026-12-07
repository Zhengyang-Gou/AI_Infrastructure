---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 02 · 合并访存与 Shared Memory Bank Conflict

> **这一篇学完要搞懂：** 同样是读写那么多字节，为什么访问步幅（Stride）一不对，HBM 有效带宽就暴跌 8 倍、Shared Memory 吞吐就暴跌 32 倍——配 32×32 网格例子一眼彻底看透。

## 1. 先看一个具体问题

你写了一个最简单的矩阵转置 Kernel：把 `32×32` 的 `float` 矩阵先读进片上 Shared Memory，再按列写回 HBM。算量几乎为零，结果实测有效带宽连显卡峰值的 1/10 都不到——因为同时踩中了 **非合并访存** 和 **32-Way Bank Conflict** 两个硬件雷区！

## 2. 合并访存（Memory Coalescing，发生在 HBM 全局显存）

GPU 以 **Warp（32 个线程）** 为单位发起 HBM 访存，硬件内存控制器以 **32 字节（Sector）/ 128 字节（Cache Line）** 为最小传输事务：

```text
✅ 合并访存（相邻线程读相邻 float，共 32×4B = 128B 连续对齐）:
   Thread 0..31 ──▶ [ addr 0 .. addr 124 ]  ──▶ 硬件合并成 1 次 128B 事务 (带宽利用率 100%!)

❌ 跨步访存（如按列读取，stride = 1024 个 float）:
   Thread 0 ──▶ addr 0    (触发 1 次 32B 事务，只用 4B，浪费 28B!)
   Thread 1 ──▶ addr 4096 (触发 1 次 32B 事务，只用 4B，浪费 28B!)
   ... 共发出 32 次独立事务，浪费 87.5% HBM 带宽！
```

- **AI Infra 锚点**：PagedAttention 的物理 KV 张量一定把 `head_dim`（128 个元素）放在最内维连续存储，就是为了确保一个 Warp 读单个 Head 的 KV 时 100% 合并访存。

## 3. Shared Memory Bank Conflict（发生在片上 SRAM）

片上 Shared Memory 被硬件划分为 **32 个独立并行存储体（Bank 0 ~ Bank 31）**，每 **4 字节（1 个 `float`）** 轮流落入下一个 Bank：`bank_id = (byte_addr / 4) % 32`。

- **规则**：同一个时钟周期内，如果 32 个线程访问 **32 个不同 Bank** → **1 周期全部并行返回**；如果 $K$ 个线程访问**同一个 Bank 里的不同地址** → 硬件被迫串行拆成 $K$ 个周期（**$K$-Way Bank Conflict**）。
- **特例（广播 Broadcast，零冲突！）**：如果 32 个线程同时读**同一个地址**，硬件只需读 1 次广播给全 Warp，**0 Conflict**。

### 3.1 经典 32×32 网格例子：一眼看懂 Padding 魔力

```text
❌ 声明 float tile[32][32]（每行恰好 32 个 float）:
   Row 0: [B0] [B1] [B2] ... [B31]
   Row 1: [B0] [B1] [B2] ... [B31]   ◀── 按列读 col=0 时，Thread 0..31 全撞在 Bank 0！
   Row 2: [B0] [B1] [B2] ... [B31]       ==> 32-Way Bank Conflict（慢 32 倍！）

✅ Padding 声明 float tile[32][33]（每行多补 1 列空槽）:
   Row 0: [B0] [B1] [B2] ... [B31] [B0]
   Row 1: [B1] [B2] [B3] ... [B0]  [B1]  ◀── 按列读 col=0 时，依次落在 B0, B1, B2...B31！
   Row 2: [B2] [B3] [B4] ... [B1]  [B2]      ==> 0 Bank Conflict（1 周期全部并行返回！）
```

> **工业进阶**：FlashAttention / CUTLASS 为不浪费 Padding 的额外 SRAM 空间，常采用 **Swizzle**（对行号和列号做按位异或 `col ^ row` 重排存储地址），同样实现零 Bank Conflict。

## 4. 合并访存 vs Bank Conflict 对比

| 维度 | 合并访存（Coalescing） | Bank Conflict |
| :--- | :--- | :--- |
| **硬件层级** | HBM 全局显存 | SM 片上 Shared Memory（SRAM） |
| **最怕什么访问模式** | 跨步/随机跳跃访存 | 同 Warp 访问同 Bank 的**不同**地址 |
| **常见解法** | 调整张量最内维布局、利用 SRAM 中转转置 | **Padding（`+1` 列）** 或 **Swizzle（异或重排）** |

## 5. 合上笔记自测

- [ ] 为什么在 `float tile[32][32]` 中，按**行**读没有 Bank Conflict，但按**列**读却触发最严重的 32-Way Bank Conflict？
- [ ] 如果一个 Warp 的 32 个线程同时读取 Shared Memory 中 `tile[0][0]` 这个完全相同的元素，会产生 32-Way Bank Conflict 吗？为什么？
- [ ] 为什么 Triton 写 Fused Softmax / RMSNorm 时我们不用手动操心 Padding 或 Swizzle？
