---
module: 02-LLM-and-GPU-Systems
submodule: 02-gpu-and-runtime
topic: 02-cuda-execution
done: false
---

# 02 · CUDA Graph 原理与使用限制

> **这一篇学完要搞懂：** 为什么小 Batch Decode 会变成 CPU Launch Bound、CUDA Graph 捕获与重放到底省掉了哪部分开销，以及它的 3 条硬约束怎么制约了推理引擎设计。

## 1. 先算一笔真实账（CPU Launch Bound 气泡）

跑一个 32 层的 7B 模型小 Batch Decode（Batch=4）：
- 单步前向要依次启动 ~300 个 CUDA Kernel（RMSNorm、RoPE、QKV、Attn、MLP、残差、采样）。
- 在 H100 上，很多小算子（Norm/RoPE/Add）在 GPU 上只跑 **2~4 µs**，但 Python + PyTorch Dispatcher + CUDA Runtime 下发一个 Kernel 却要花 **10~20 µs**！
- 结果：GPU 每算 3 µs 就干等 CPU 12 µs，单步耗时 **60%+ 全是空白气泡**——此时加再贵的显卡算力都毫无用处！

## 2. 它是怎么工作的？（Capture → Instantiate → Replay）

```text
Eager 逐个下发:
  CPU: [PyTorch分发+Launch K1] [Launch K2] [Launch K3] ... (300 次驱动开销)
  GPU:            [K1]            [K2]        [K3]         (满屏气泡!)

CUDA Graph 重放:
  启动阶段 (只做 1 次): 开启 Stream Capture，把 300 个 Kernel 及依赖关系录成一张静态 DAG 图并实例化
  推理阶段 (每步执行):
  CPU: [把新输入拷进固定地址] ──▶ [cudaGraphLaunch (仅 1 次极轻下发!)]
  GPU:                              [K1][K2][K3]...[K300]  (硬件微秒级无缝衔接，零气泡!)
```

- **底层省掉了什么？**
  1. 彻底跳过所有 Python 解释器循环与 PyTorch C++ Dispatcher 寻址；
  2. 跳过每次 `cudaLaunchKernel` 的参数校验、驱动锁和用户态→驱动态拷贝；
  3. 整张图已固化在驱动/硬件里，一次 Replay 全量发射。

## 3. CUDA Graph 的 3 条死限制（以及推理引擎的绕法）

| 死限制 | 为什么受限 | 推理引擎的标准绕法 |
| :--- | :--- | :--- |
| **1. 张量内存地址（指针）固定** | 图里录死的是每个 Kernel 参数里的 GPU 显存首地址 | 启动时分配固定 Static Input Buffer，每步 `replay()` 前用 `static_buf[:B].copy_(real_input)` 覆写数据 |
| **2. 张量形状（Shape）固定** | Kernel 的 Grid/Block 维度在捕获时已写死 | 启动时按离散档位预捕获多张图（如 `B = 1, 2, 4, 8, 16, 24, 32...`），运行时把 `B=5` 向上 Padding 到 `8` 跑 `Graph(8)` 再切掉尾部的 3 条假结果 |
| **3. 图内严禁 CPU 控制流与同步** | 捕获时只是“录像”并不真算，遇到 `.item()` / `if gpu_val > 0` / 动态 `cudaMalloc` 直接报错 | 彻底消除热路径里的隐式同步与动态分配 |

## 4. 最小代码：PyTorch CUDA Graph 捕获与重放

```python
import torch

static_x = torch.empty((8, 4096), device="cuda", dtype=torch.float16)
weight = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)

# 1. Warmup（必须在独立非默认流上预热，初始化 cuBLAS handle 与缓存池）
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        static_y = static_x @ weight
torch.cuda.current_stream().wait_stream(s)

# 2. Capture 录像
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_y = static_x @ weight

# 3. 运行时：覆写固定输入地址 -> 1 次 Replay -> 读固定输出地址
real_x = torch.randn((8, 4096), device="cuda", dtype=torch.float16)
static_x.copy_(real_x)
g.replay()
```

## 5. 合上笔记自测

- [ ] 为什么 CUDA Graph 在长 Prompt Prefill 阶段几乎看不到加速，但在小 Batch Decode 阶段能提速 20%~50%？
- [ ] 为什么在 `torch.cuda.graph(g)` 捕获之前，必须先跑几轮 Warmup？
- [ ] 如果当前 Batch Size = 13，而引擎只捕获了 `[1, 2, 4, 8, 16, 32]` 几档图，引擎怎么用 `Graph(16)` 跑完且不污染 KV Cache？
