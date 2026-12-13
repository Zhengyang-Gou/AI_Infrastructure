---
module: 06-Profiling-and-Benchmarking
submodule: 01-profiling-tools
topic: 01-profiling-tools
done: false
---

# 01 · Nsight Systems（nsys）Timeline 读图

> **这一篇学完要搞懂：** 怎么只抓推理稳态几秒钟的 `nsys` 报告（不把模型加载和编译也抓进去），以及打开 Timeline 后怎么一眼认出 4 类核心瓶颈。

## 1. 先看一个具体问题与全栈排障漏斗

你发现 4 卡 vLLM 吞吐比预期低 40%，但 `nvidia-smi` 上的 `GPU-Util` 一直显示 95%——**注意：`GPU-Util` 只是“过去采样窗口内任意时刻有 Kernel 在跑的时间比例”，哪怕卡上只跑着一个通信等待 Kernel 或只用了 1% 算力的小算子，它也会显示 99%！**

面对线上推理变慢，绝不能上来盲目抓包，而是按**自顶向下四层漏斗**逐级缩小范围：

```text
1. 服务监控指标 (TTFT / P99 ITL / KV 使用率 / 排队长度) ──▶ 判断是排队、Prefill 慢还是 Decode 抖动
     ▼
2. nvidia-smi / DCGM (显存、温度、功耗、NVLink/PCIe 粗看) ──▶ 排除降频、显存打满抢占、硬件故障
     ▼
3. Nsight Systems (nsys) —— 系统级全貌时间线 (本篇主角!)  ──▶ 定位 CPU 调度气泡、隐式同步、NCCL 通信占比
     ├─ 若看到某段 Python 调度/显存异常 ──▶ 用 PyTorch Profiler 追 Python 调用栈与显存快照
     └─ 若零气泡但单个 Kernel 跑得太慢 ──▶ 用 Nsight Compute (ncu) 钻进单 Kernel 查 Roofline 与 Warp Stalls
```

## 2. 怎么抓 `nsys` 包？（避开权重加载与 CUDA Graph 捕获冷启动）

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
