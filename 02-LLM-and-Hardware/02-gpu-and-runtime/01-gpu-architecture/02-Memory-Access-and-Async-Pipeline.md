---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 02 · 合并访存、Bank Conflict 与异步流水线

> **这一篇学完要搞懂：** 为什么同样读写那么多字节，访存布局一错带宽就暴跌 8～32 倍；`LDG.128` 向量化与 `cp.async` 异步多级缓冲（对应 Triton `num_stages`）如何把 HBM 延迟藏进计算里，以及 L2 Block Swizzling 如何减少跨 SM 缓存抖动。

## 1. 先看一个具体问题

你写了一个看似简单的转置或 GEMM Kernel，结果实测有效带宽连显卡峰值的 1/10 都不到；换成 Triton 后，把 `num_stages` 从 `1` 调到 `3` 性能却突然暴涨 40%。这背后对应 GPU 访存子系统的 **四道生死关**：**HBM 合并与向量化 → SMEM 无 Bank Conflict → `cp.async` 异步流水线 → L2 局部性重排**。

## 2. HBM 合并访存（Coalescing）与 `LDG.128` 向量化

GPU 以 **Warp（32 线程）** 为单位向 HBM 发起全局内存请求，内存控制器以 **32 字节（Sector）/ 128 字节（Cache Line）** 为最小粒度传输：

```text
✅ 合并访存（相邻线程读相邻 float，32×4B = 128B 连续对齐）:
   Thread 0..31 ──▶ [ addr 0 .. addr 124 ]  ──▶ 合并为 1 次 128B (4 Sector) 事务，带宽利用率 100%

❌ 跨步访存（如按列读 stride = 1024 个 float）:
   Thread 0 ──▶ addr 0    (触发 1 次 32B Sector，只用 4B，浪费 28B!)
   Thread 1 ──▶ addr 4096 (触发 1 次 32B Sector，只用 4B，浪费 28B!)
   ... 共发 32 次独立 Sector，浪费 87.5% HBM 带宽！
```

### 2.1 向量化加载（`LDG.128` / `float4`）
单靠合并访存还不够——如果每个线程一次只读 1 个 `FP16`（2 B），读完 128 字节需要发射多条标量访存指令，极易把 Warp Scheduler 的发射端口和 LD/ST 队列塞爆。
- **做法**：把连续地址强转为 **`float4` / `int4`（128 bit = 16 字节 = 8 个 FP16）**，编译出单条 **`LDG.E.128`** 指令；
- **收益**：访存指令数直接砍成 **1/4（对 FP32）或 1/8（对 FP16）**，单 Warp 一条指令就能拉回 `32 × 16 B = 512 B`（4 条完整 Cache Line）；
- **前提**：首地址必须 **16 字节对齐**（这也是为什么大模型 `head_dim=128`、隐藏层维度都天然是 8/16 的倍数）。
- **AI Infra 锚点**：PagedAttention 物理 KV 张量一定把 `head_dim` 放在最内维连续存放，正是为了让 Warp 读单头 KV 时同时吃满**合并访存 + 128-bit 向量化**。

## 3. Shared Memory 32-Bank 冲突：Padding vs Swizzle

SM 片上 Shared Memory 被硬件划分为 **32 个独立并行存储体（Bank 0 ~ Bank 31）**，每 **4 字节** 轮流落入下一个 Bank：`bank_id = (byte_addr / 4) % 32`。

- **并行条件**：同周期内 32 个线程访问 **32 个不同 Bank** → **1 周期并行返回**；若 $K$ 个线程访问**同一 Bank 的不同地址** → 串行拆成 $K$ 周期（**$K$-Way Bank Conflict**）。
- **广播特例（0 Conflict）**：若多个线程同时读**同一地址**，硬件读一次后广播给全 Warp，**无冲突**。
- **64-bit / 128-bit 访问**：当线程用 `float2`（8 B）或 `float4`（16 B）读 SMEM 时，单条请求会被拆成 2 个或 4 个 16-thread / 8-thread 阶段执行，Bank 冲突在每个子阶段内独立判定。

### 3.1 经典 32×32 网格：Padding 怎么消冲突？

```text
❌ float tile[32][32]（每行恰好 32 个 float）:
   Row 0: [B0] [B1] [B2] ... [B31]
   Row 1: [B0] [B1] [B2] ... [B31]   ◀── 按列读 col=0 时，Thread 0..31 全撞 Bank 0！
   Row 2: [B0] [B1] [B2] ... [B31]       ==> 32-Way Bank Conflict（慢 32 倍！）

✅ Padding：float tile[32][33]（每行多补 1 列空槽）:
   Row 0: [B0] [B1] [B2] ... [B31] [B0]
   Row 1: [B1] [B2] [B3] ... [B0]  [B1]  ◀── 按列读 col=0 时，依次落在 B0, B1, B2...B31！
   Row 2: [B2] [B3] [B4] ... [B1]  [B2]      ==> 0 Bank Conflict（1 周期并行返回！）
```

### 3.2 工业标配：Swizzle（异或重排，零空间浪费）
Padding 会浪费宝贵的 Shared Memory 容量，且破坏 16 字节对齐（妨碍 `LDG.128` / `LDS.128`）。FlashAttention / CUTLASS 普遍采用 **Swizzle**：
- 写入和读取 `tile[row][col]` 时，对列块号做按位异或 **`phys_col = col ^ row`**（因为 `XOR` 是双射且自反，不同行在同一逻辑列上必然映射到不同 Bank）；
- **效果**：**不增加 1 字节额外 SRAM 占用**，既保持 128-bit 向量化对齐，又让按行读和按列读同时做到 **0 Bank Conflict**！

## 4. 异步拷贝流水线：`cp.async` 与 Triton `num_stages` 的真相

早期（Volta/Turing）把一块 Tile 从 HBM 搬进 Shared Memory 必须走 **`HBM → Register → SMEM`**：不仅白白占用大量寄存器做中转，而且搬完当前块才能算当前块，算力单元干等 HBM 400+ 周期。

Ampere 起硬件引入 **`cp.async`（异步拷贝指令）**，配合 **软件多级缓冲（Multi-Buffering）** 彻底改写流水线：

```text
传统同步搬运（串行气泡）:
  [Load Tile 0: HBM→Reg→SMEM]──▶[Compute Tile 0]──▶[Load Tile 1]──▶[Compute Tile 1]

cp.async + Multi-Buffering（num_stages = 3，绕过寄存器，算搬重叠）:
  异步搬运流: [cp.async Tile 0][cp.async Tile 1][cp.async Tile 2][cp.async Tile 3]...
  计算流水线:                   [Compute Tile 0][Compute Tile 1][Compute Tile 2]...
```

- **核心收益 1（省寄存器）**：`cp.async` 由硬件直接从 HBM/L2 写入 SMEM，**彻底绕过 Register File**，降低 Register Pressure。
- **核心收益 2（藏延迟）**：计算 Tile $k$ 时，硬件在后台异步预取 Tile $k+1, k+2$ 到 SMEM 环形缓冲区；**Triton 里的 `num_stages` 参数本质就是 SMEM 环形缓冲的槽位数**——增大 `num_stages` 能盖住更长 HBM 延迟，但代价是成倍消耗 Shared Memory（可能压低 Occupancy，见第 04 篇）。

> **演进衔接**：Hopper 进一步把 `cp.async` 升级为硬件多维 DMA 引擎 **TMA**（单线程发射 + 自动 Swizzle），见 [02 · Hopper / Blackwell 与单机拓扑](../02-hopper-blackwell-and-topology/README.md)。

## 5. L2 Cache 局部性与 Block Swizzling（Grid 排布）

在大矩阵乘 $C = A \times B$ 中，假设结果矩阵 $C$ 按 $128 \times 128$ 切成了 $64 \times 64$ 个输出 Tile（4096 个 Thread Block）。如果按朴素的行优先顺序发射 Block：
- 第 1 波（132 个 SM）瞬间把整行 $B$ 矩阵的 64 列全拉进 L2，**50 MB 的 L2 根本装不下**，后面的列把前面的列全冲出 L2；等算下一行时，$B$ 又得从慢得多的 HBM 重新读一遍！
- **解法（L2 Block Swizzling / Group-M Rasterization）**：把相邻 `GROUP_SIZE_M`（如 8）行的输出块打成竖条组（Z 字形/蛇形顺序）优先调度——让当前同时在跑的 132 个 SM 集中在少数几行 $A$ 和少数几列 $B$ 上，**把共享的 $A$/$B$ 块死死锁在 50 MB L2 Cache 里反复复用**，大幅削减 HBM 真实流量！（这也是 Triton 官方 Matmul 教程里 `GROUP_SIZE_M` 的唯一原因。）

## 6. 合上笔记自测

- [ ] 为什么已经做到了 32 线程连续合并访存，写高性能 Kernel 时还要强转成 `float4`（`LDG.128`）去读？
- [ ] Padding（`tile[32][33]`）和 Swizzle（`col ^ row`）都能消除 Bank Conflict，为什么 FlashAttention / CUTLASS 更偏爱 Swizzle？
- [ ] Triton 调优参数里的 **`num_stages`** 底层对应什么硬件机制？是不是 `num_stages` 越大越好？
- [ ] 在大尺寸 GEMM 中，为什么要对 Thread Block 的调度顺序做 **L2 Block Swizzling（`GROUP_SIZE_M`）**？

> [!note]- 参考答案
>
> 1. **减少指令发射次数与 LD/ST 队列压力**：同样搬运 512 字节，`float` 标量需要 4 条访存指令（FP16 需 8 条），而 `LDG.128` 只需 1 条指令即可发射完，极大解放 Warp Scheduler 发射槽与访存队列带宽（前提是地址 16 字节对齐）。
>
> 2. **零额外 SRAM 开销且保持 128-bit 对齐**：Padding 每行多出的空列既浪费极度稀缺的 Shared Memory 容量，又会让奇数行首地址失去 16 字节对齐，导致无法使用高效的 128-bit 向量化指令（`LDG.128` / `LDS.128`）；Swizzle 通过按位异或重排地址，不占多余空间且完美保留向量对齐。
>
> 3. **对应基于 `cp.async`（或 TMA）的 SMEM 多级环形缓冲深度**：用于在计算当前 Tile 时提前异步预取后续 `num_stages - 1` 个 Tile 以掩盖 HBM 延迟。不是越大越好——每多 1 级缓冲，单 Block 消耗的 Shared Memory 成倍增加，超过 SM 容量上限会直接压缩 Occupancy 甚至编译报错。
>
> 4. **提高 50 MB L2 Cache 命中率、减少 HBM 重复读取**：朴素行优先发射会让同时活跃的上百个 SM 扫描过宽的 $B$ 矩阵列范围，把 L2 冲穿（Thrashing）；按 `GROUP_SIZE_M` 蛇形分组发射，让同波次 SM 共享高度重合的 $A$ 行和 $B$ 列切片，将 HBM 读转化成高速 L2 命中。

[返回专题目录](README.md) · [上一篇：SM 微架构、Tensor Core 与存储层级](01-SM-Microarchitecture-and-Tensor-Core.md) · [下一篇：Warp 执行模型与片内通信原语](03-Warp-Execution-and-Communication.md)
