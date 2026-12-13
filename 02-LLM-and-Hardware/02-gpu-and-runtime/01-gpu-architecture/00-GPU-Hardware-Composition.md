---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 01-gpu-architecture
done: false
---

# 00 · GPU 整卡硬件组成与宏观架构

> **这一篇学完要搞懂：** 先不扎进单个 SM 或 Warp 细节，而是从**一整张物理显卡（板卡 → GPU Die 芯片 → GPC/TPC/SM 阵列 → L2/HBM/Copy Engine）**自顶向下看清 GPU 到底是由哪些硬件拼起来的、它为什么长得和 CPU 完全不同，以及 CUDA 软件抽象怎么落到这些物理部件上。

## 1. 先看一个根本问题：同样是硅片，GPU 为什么长得和 CPU 完全不同？

CPU 和 GPU 面对的不是同一类任务，因此对宝贵的芯片晶体管面积做了截然相反的分配：

```text
┌─────────────────── CPU 芯片 (延迟优先) ───────────────────┐
│ ┌──────────┐ ┌──────────┐ ┌────────────────────────────┐ │
│ │ 复杂控制  │ │ 复杂控制  │ │                            │ │
│ │(分支预测/ │ │(乱序执行) │ │       超大 L2 / L3 Cache    │ │
│ │ 预取/重排)│ │          │ │     (让单线程尽量不访问内存) │ │
│ ├────┬─────┤ ├────┬─────┤ │                            │ │
│ │ALU │ ALU │ │ALU │ ALU │ └────────────────────────────┘ │
│ └────┴─────┘ └────┴─────┘                                │
└──────────────────────────────────────────────────────────┘

┌─────────────────── GPU 芯片 (吞吐优先) ───────────────────┐
│ ┌──────────────────────────────────────────────────────┐ │
│ │       GigaThread Engine (全局 Block 硬件分发器)        │ │
│ ├────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┤ │
│ │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ .. │ │
│ ├────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤ │
│ │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ .. │ │  ◀ 晶体管绝大部分铺满
│ ├────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤ │    上百个极简计算阵列 SM
│ │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ SM │ .. │ │
│ ├────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┤ │
│ │        全局共享 L2 Cache + HBM 内存控制器 + Copy Engine │ │
│ └──────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────┘
```

- **CPU（Latency-oriented）**：为了把**单条线程**跑得越快越好，花了 70%–80% 晶体管造分支预测、乱序执行引擎和几十/上百 MB 缓存；计算单元（ALU）本身反而不大。
- **GPU（Throughput-oriented）**：把分支预测、乱序执行统统砍掉，把晶体管密密麻麻铺成**上百个精简多处理器（SM）**，同时配极宽的显存总线（HBM）——单线程跑得很慢，但**成千上万个线程同时算矩阵、同时读显存**时，整卡算力与带宽碾压 CPU 两个数量级。

## 2. 从外到内逐层放大：一张 GPU 显卡是由什么组成的？

以数据中心主力卡 **NVIDIA H100 SXM（80 GB）** 为物理标本，按 **板卡 → 芯片 Die → 计算阵列 → 外围总线** 逐层拆解：

### 2.1 第一层：整张显卡板卡（Package / Module）

掀开散热片，一块 SXM GPU 模块上最醒目的是通过 **CoWoS 硅中介层（Silicon Interposer）** 贴在一起的“1 颗核心 + 5–6 颗显存堆叠”：

```text
                      ┌─── PCIe Gen5 x16 接口 (连主板 CPU / Host DRAM / NIC)
                      ▼
┌───────────────────────────────────────────────────────────────────┐
│  [ HBM3 ]  ┌─────────────────────────────────────────┐  [ HBM3 ]  │
│  [ HBM3 ]──┤          GPU Die（核心计算裸片）          ├──[ HBM3 ]  │
│  [ HBM3 ]  │  GigaThread + 8×GPC(132 SM) + 50MB L2   │  [ HBM3 ]  │
│            └─────────────────────────────────────────┘            │
└───────────────────────────────────────────────────────────────────┘
                      ▲
                      └─── 18 条 NVLink 4.0 链路 (连同机 NVSwitch 与其他 7 张 GPU)
```

- **1 颗 GPU Die（计算核心裸片）**：所有计算单元、片上缓存和调度器都在这块约 `814 mm²` 的硅片上。
- **5–6 颗 HBM3 显存堆叠（High Bandwidth Memory）**：不是普通显卡四周焊在 PCB 上的 GDDR，而是把多层 DRAM 芯片垂直堆叠起来，紧贴 GPU Die 放在同一块硅中介层上，拉出 **5120-bit 超宽位宽**，这才换来 **3.35 TB/s** 的恐怖显存带宽（H100 实际封装 6 颗栈、启用 5 颗共 80 GB）。
- **两大对外通信口**：
  - **PCIe 接口**：通向 Host CPU 内存（系统启动下发 Kernel、传输入 Token、KV Swap）；
  - **NVLink 接口**：通向同机其他 GPU / NVSwitch（多卡 TP / EP 高速卡间通信）。

### 2.2 第二层：GPU Die 内部五大核心子系统

放大中间那颗 **GPU Die**，整颗芯片由 **5 个功能子系统** 拼装而成：

1. **Host Interface + GigaThread Engine（全局大管家）**
   - **Host Interface**：接收 CPU 通过 PCIe 发来的 CUDA Kernel 启动命令与参数（放在 GPU 命令队列里，这就是为什么 CUDA Kernel Launch 可以异步返回）。
   - **GigaThread Engine（全局硬件调度器）**：把一个 Grid 里成百上千个 Thread Block，像发牌一样源源不断地派发给下面有空闲资源的 SM。
2. **计算阵列层级：`GPC → TPC → SM`（芯片算力主体）**
   - 芯片不会把 132 个 SM 乱堆一团，而是按三级物理网格整齐排布：
     - **GPC（Graphics Processing Cluster，处理集群）**：H100 共 **8 个 GPC**，每个 GPC 是芯片上独立的一大片计算分区；
     - **TPC（Texture Processing Cluster）**：每个 GPC 下挂多个 TPC（图形渲染历史遗留命名），**每个 TPC 内部包含 2 个 SM**；
     - **SM（Streaming Multiprocessor，流式多处理器）**：真正执行 CUDA 计算的核心砖块！H100 完整裸片设计了 144 个 SM，出厂时屏蔽少量有制造缺陷的 SM 以提高良率，最终交付 **132 个 SM**（具体 SM 内部 4 分区结构见下一篇 [01 · SM 微架构](01-SM-Microarchitecture-and-Tensor-Core.md)）。
3. **片上交叉开关（Crossbar / NoC）+ 全局共享 L2 Cache**
   - 位于芯片中央，连接所有 132 个 SM 与外围 HBM 控制器；
   - H100 配有 **50 MB 全局 L2 Cache**（所有 SM 共享，不像 L1/SMEM 那样私属于单个 SM），是跨 SM 复用热权重与索引的必经枢纽。
4. **HBM 内存控制器（Memory Controllers）**
   - 紧贴芯片左右边缘，负责把来自 L2 Cache 的读写请求翻译成底层 HBM3 颗粒的物理通道事务，并将相邻 Warp 的请求聚合成大块高速读写。
5. **Copy Engines（独立硬件 DMA 拷贝引擎）**
   - **关键认知**：数据搬运（PCIe H2D/D2H 拷贝）**不需要占用计算 SM**！GPU 芯片里配有专门的硬件 Copy Engine（DMA），因此可以在 SM 全力跑矩阵计算的同时，让 Copy Engine 在另一条 CUDA Stream 上后台拷贝下一批输入数据或卸载 KV Cache（**Compute–Copy Overlap** 的物理前提）。

## 3. 软件编程模型怎么精准落到物理硬件上？

写 CUDA / Triton 时我们面对的是一套软件概念，把它们一一钉在上面的物理硬件上，整张 GPU 就彻底通透了：

| 软件概念（CUDA / Triton） | 映射到的物理硬件部件 | 关键生命周期约束 |
| :--- | :--- | :--- |
| **Kernel / Grid** | 整颗 **GPU Die**（由 **GigaThread Engine** 接管分发） | 一次 Kernel Launch 提交一个 Grid |
| **Thread Block（CTA）** | 被派发到**某 1 个 SM** 上执行 | **一旦落到某个 SM，直到执行结束绝不迁移**；同 Block 线程共享该 SM 的 Shared Memory |
| **Warp（32 个线程）** | SM 内部 **1 个 Sub-partition 的 Warp Scheduler** | 硬件真实调度与指令发射的最小单位 |
| **Thread（单个线程）** | 1 条硬件 Lane + 私有 **Register** | 每个线程拥有独立寄存器切片，切 Warp 零保存开销 |
| **`cudaMemcpyAsync`（H2D/D2H）** | 芯片上的独立 **Copy Engine（DMA）** | 不占 SM 算力，可与 Kernel 在不同 Stream 上并行重叠 |
| **多卡 All-Reduce / All-to-All** | **NVLink** 接口（机内）或 **PCIe → NIC**（机间 RDMA） | 带宽比 HBM 低一个数量级，决定分布式并行切分策略 |

## 4. 把整张卡串起来：一次 LLM 推理请求在 GPU 上的物理旅途

以 vLLM 执行一步 Decode 前向为例，看上面所有硬件部件如何联动：

```text
1. CPU 准备好的 input_ids / block_table (Pinned Host DRAM)
     ──[PCIe Gen5]──▶ Copy Engine (DMA) 异步写入 HBM3
2. CPU 经 Host Interface 向 GPU 推送 Kernel Launch 命令（或一次性 Replay CUDA Graph）
3. GigaThread Engine 拆出数百个 Thread Block，分发到 132 个 SM 上并行开跑
4. 各 SM 经 Crossbar → L2 Cache → HBM 控制器，以 3.35 TB/s 把模型权重与历史 KV Cache 读入片上 SRAM/寄存器
5. 每个 SM 内部 Tensor Core + CUDA Core + SFU 算完本层投影、Attention 与 MLP，结果经 L2 写回 HBM3
6. 多卡 TP 场景下，各卡通过 NVLink 4.0（900 GB/s）完成 All-Reduce，进入下一层 Transformer Block
```

看清了这张“整卡地图”，接下来就可以顺理成章地把镜头推进到**单个 SM 内部**，看它里面的 4 个分区、Tensor Core、访存流水线和调度细节了。

## 5. 合上笔记自测

- [ ] CPU 和 GPU 在芯片晶体管面积分配上最核心的设计取舍是什么？
- [ ] 一颗完整 GPU Die 内部主要有哪 5 大硬件子系统？`GigaThread Engine` 和 `Copy Engine` 分别干什么？
- [ ] 为什么 CUDA 里一个 Thread Block 一旦被调度到某个 SM 上，就不能中途迁移到另一个 SM？
- [ ] 为什么 GPU 能在 SM 100% 满载跑模型前向的同时，异步把下一批输入数据从 CPU 内存拷贝到 HBM？

> [!note]- 参考答案
>
> 1. **低延迟 vs 高吞吐的晶体管取舍**：CPU 把大部分面积花在分支预测、乱序执行控制逻辑和大容量多级缓存上，追求单线程最低延迟；GPU 砍掉复杂控制逻辑，把面积铺满上百个精简 SM 与超宽 HBM 总线，追求成千上万线程并发时的极致整卡吞吐。
>
> 2. **五大子系统**：① Host Interface + **GigaThread Engine**（接收 CPU 命令并将 Grid 里的 Thread Block 分发给空闲 SM）；② **GPC → TPC → SM** 计算阵列；③ Crossbar + **全局共享 L2 Cache**；④ **HBM 内存控制器**；⑤ **Copy Engine（独立 DMA 引擎**，专门负责 PCIe H2D/D2H 拷贝，不消耗 SM 算力）。
>
> 3. **Block 级状态绑死在当前 SM 的片上物理资源上**：一个 Block 启动后，它使用的 Shared Memory（SRAM）、寄存器切片以及 `__syncthreads()` 硬件栅栏全部分配在所在 SM 的本地物理硅片上，没有跨 SM 迁移片上状态的硬件通路，因此必须在该 SM 上常驻直至运行完毕。
>
> 4. **因为数据拷贝由独立于 SM 的硬件 Copy Engine（DMA）执行**：只要使用锁页内存（Pinned Memory）并在独立的 CUDA Stream 上调用 `cudaMemcpyAsync`，Copy Engine 走 PCIe 总线写 HBM 的过程与 SM 跑 Tensor Core 计算在物理硬件上互不阻塞，从而实现 Compute–Copy Overlap。

[返回专题目录](README.md) · [下一篇：SM 微架构、Tensor Core 与存储层级](01-SM-Microarchitecture-and-Tensor-Core.md)
