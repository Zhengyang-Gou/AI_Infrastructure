---
module: 02-LLM-and-GPU-Systems
submodule: 04-profiling-and-benchmark
topic: 01-profiling-tools
done: false
---

# 01 · Nsight Systems（nsys）Timeline 读图

> **这一篇学完要搞懂：** 怎么只抓推理稳态几秒钟的 `nsys` 报告（不把模型加载和编译也抓进去），以及打开 Timeline 后怎么一眼认出 4 类核心瓶颈。

## 1. 先看一个具体问题

你发现 4 卡 vLLM 吞吐比预期低 40%，但 `nvidia-smi` 上的 `GPU-Util` 一直显示 95%——**注意：`GPU-Util` 只是“过去采样窗口内任意时刻有 Kernel 在跑的时间比例”，哪怕卡上只跑着一个通信等待 Kernel 或 1% 算力的小算子，它也会显示 99%！** 唯一可信的证据是 **`nsys` 系统级 Timeline**。

## 2. 怎么抓包？（避开权重加载与 CUDA Graph 捕获冷启动）

```bash
# 方式 1：延迟等待模型加载和 warmup 完成后，只抓稳态 10 秒
nsys profile -o vllm_trace \
  --trace=cuda,nvtx,osrt \
  --delay=60 --duration=10 \
  --cuda-graph-trace=node \        # 展开 CUDA Graph 内部节点，否则整张图只显示一个黑盒
  python bench_vllm.py

# 方式 2：配合代码里 torch.cuda.profiler.start()/stop() 精准抓某几步 Step
nsys profile -o step_trace --capture-range=cudaProfilerApi --stop-on-exit=true python run.py
```

## 3. 打开 Timeline 后一眼识别 4 类瓶颈

```text
1. CPU Launch Bound（气泡明显）:
   CPU (CUDA API): [Launch]    [Launch]    [Launch]
   GPU (Stream 0):   [K1]        [K2]        [K3]      <-- GPU 行大片空白，CPU 在拼命追赶！
   -> 解法：开 CUDA Graph / Piecewise Graph / 异步调度 / 查 Python 调度开销

2. 隐式 CPU-GPU 同步（长条等待）:
   CPU (CUDA API): [======= cudaStreamSynchronize =======]
   GPU (Stream 0): [K1][K2]                               [空闲等待 CPU 重新下发]
   -> 解法：干掉 .item() / .cpu() / torch.nonzero()，改为双步异步回传

3. 显存带宽受限（Memory Bound）:
   GPU (Stream 0): [长 GEMV][长 RMSNorm][长 Attn]       <-- 紧密贴合零气泡，但单 Kernel 耗时接近 字节数/HBM带宽
   -> 解法：增大 Batch、开 W4A16/FP8、算子融合

4. 通信占比过高（NCCL Bound）:
   GPU (Compute):  [GEMM]                 [GEMM]
   GPU (NCCL):           [== AllReduce ==]             <-- 通信与计算串行、无 Overlap 或跨 PCIe/NUMA 降速
   -> 解法：检查 NVLink / topo、改异步 Overlap 或调整并行策略
```

## 4. 合上笔记自测

- [ ] 为什么 `nvidia-smi` 显示 `GPU-Util 98%` 不能证明你的推理系统没有瓶颈？
- [ ] 在 `nsys` Timeline 上，如何区分「CPU Launch Bound」和「Memory Bandwidth Bound」？
- [ ] 抓 vLLM 稳态推理 Trace 时，为什么要加 `--delay`（或 `cudaProfilerApi`）和 `--cuda-graph-trace=node`？
