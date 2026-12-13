---
module: 02-LLM-and-Hardware
submodule: 02-gpu-and-runtime
topic: 04-pytorch-runtime
done: false
---

# 01 · PyTorch Caching Allocator 与显存碎片

> **这一篇学完要搞懂：** PyTorch 显存分配器内部怎么通过 Small/Large Pool 分池与切块合并管理显存、为什么 `del tensor` 后 `nvidia-smi` 不降且容易因外部碎片 OOM、`expandable_segments` 怎么缓解碎片，以及 vLLM 为何用 `profile_run` 彻底绕开动态分配。

## 1. 先看一个具体问题

你明明算出来卡上还有 15 GB 空闲显存，申请一个 4 GB Tensor 却报了：
`CUDA out of memory (76.00 GiB reserved, 62.00 GiB allocated, 14.00 GiB free in PyTorch pool)`。
多出来的 14 GB 既没被存活 Tensor 占用，也没还给 CUDA 驱动，全碎成了几十块几百 MB 的空洞——卡在了 **PyTorch Caching Allocator** 的内部池子里！

## 2. 它是怎么工作的？（分池 + 切块合并 + 碎片根因）

直接调底层 `cudaMalloc / cudaFree` 不仅极慢（毫秒级），而且会**隐式全局同步 GPU（彻底打断异步流水线）**。因此 PyTorch 在用户态自己包了一层 **Caching Allocator（缓存显存分配器）**：

```text
GPU 物理显存 ──cudaMalloc(大段 Segment)──▶ [PyTorch Caching Allocator 池 (reserved)]
                                              ├─ Small Pool (≤ 1 MB 小张量，按 2 MB 段批量申请)
                                              ├─ Large Pool (> 1 MB 大张量，按 20 MB+ 或整块申请)
                                              │    ├─ 正在使用 (allocated)
                                              │    └─ 已 del 归还池中 (cached / 等待复用，暂不还给驱动)
                                              └─ 跨 Stream 保护：未完成的 record_stream 块延迟释放
```

### 2.1 外部碎片是怎么产生的？（为什么 `reserved - allocated = 14 GB` 还是 OOM？）
1. **切块（Split）**：PyTorch 向驱动申请一块 2 GB 的大段（Segment），当你申请 300 MB 时，它把这 2 GB 切出 300 MB 给你，剩下 1.7 GB 留作空闲块；
2. **交替生命周期导致空洞**：长短生命周期张量（例如常驻权重/KV 与临时 Prefill 激活）交错切分大段后，短张量释放留下的空洞被两侧存活张量夹死，**无法合并（Coalesce）成一块连续 4 GB**；
3. 此时你想再要 4 GB 连续显存，池里虽然零散加起来有 14 GB，但找不出 1 块连续 4 GB，只能再调 `cudaMalloc`——而驱动手里也没余量了，瞬间 OOM！

### 2.2 两种工业级应对手段
- **PyTorch 侧（缓解）**：设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`——底层改用 CUDA 虚拟内存管理 API（`cuMemCreate` / `cuMemMap`），允许将**物理上不连续的显存页映射成逻辑连续的大段**，大幅缓解大张量外部碎片（早期版本则靠调 `max_split_size_mb` 禁止切碎大块）。
- **推理引擎侧（根治：vLLM `profile_run` + 静态大池）**：
  1. 加载完权重后，按上限 `max_num_batched_tokens` 空跑一次 dummy `profile_run()`，实测瞬时激活峰值与分配器预留开销；
  2. 算出精确余量后，**一次性静态申请整块连续 `int8` 物理 KV 显存池**；
  3. 运行期所有请求只在静态池里按 `BlockTable` 借还固定大小 Block，**热路径近乎零大块动态分配**，彻底杜绝运行期碎片 OOM。

## 3. 容易混的三个显存观测口径

| 指标 / 工具 | 测的是什么 | 常见误解 |
| :--- | :--- | :--- |
| **`torch.cuda.memory_allocated()`** | 当前存活 Tensor 实占字节数 | 不包含缓存池空洞和 CUDA Context |
| **`torch.cuda.memory_reserved()`** | PyTorch 缓存池向驱动申请的总量 | `del x` 后不会立刻下降（留在池中供下次复用）；调 `empty_cache()` 仅归还**完全空闲的整段** |
| **`nvidia-smi`** | 整进程占用显存（CUDA Context + cuBLAS 句柄 + `reserved`） | 看到占满 90% 不代表显存泄漏，vLLM 默认 `gpu_memory_utilization=0.9` 主动吃满做 KV 池 |

## 4. 合上笔记自测

- [ ] 为什么 PyTorch 不在每次创建/销毁 Tensor 时直接调用 `cudaMalloc` 和 `cudaFree`？
- [ ] `reserved` 远大于 `allocated` 却依然报 OOM，底层是怎么发生的？`expandable_segments:True` 为什么能缓解它？
- [ ] 为什么在训练或推理代码里频繁手动调用 `torch.cuda.empty_cache()` 往往既救不了真 OOM，还会拖慢性能？

> [!note]- 参考答案
>
> 1. **`cudaMalloc`/`cudaFree` 极慢且会触发隐式 GPU 同步**：每次系统级显存分配/释放都要走内核驱动锁并可能同步所有流，会彻底打断异步执行流水线；Caching Allocator 把大块显存留在用户态池中切分复用，将分配耗时降到微秒级。
>
> 2. **外部碎片导致找不到足够大的连续空闲块**：池里空闲字节总量虽然够，但被存活张量切割得支离破碎无法合并。`expandable_segments:True` 借助 CUDA 虚拟地址映射（`cuMemMap`），可以把物理上分散的显存段拼成逻辑连续的虚拟地址空间，从根源减少因连续性不足引发的 OOM。
>
> 3. **只能归还完全空闲的大段，且触发驱动开销**：`empty_cache()` 不会压缩或移动正在使用的张量，被碎片占住的段照样还不了；相反，它把本来能复用的空闲段退给驱动，下一步再分配又得重新走昂贵的 `cudaMalloc`（注意：PyTorch 在真正 OOM 前内部本身就会自动尝试一次回收重试）。

[返回专题目录](README.md) · [下一篇：torch.compile 与算子融合](02-Torch-Compile-and-Fusion.md)
