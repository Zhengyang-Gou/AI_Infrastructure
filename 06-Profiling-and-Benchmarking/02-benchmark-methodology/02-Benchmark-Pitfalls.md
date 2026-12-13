---
module: 06-Profiling-and-Benchmarking
submodule: 02-benchmark-methodology
topic: 02-benchmark-methodology
done: false
---

# 02 · 推理 Benchmark 常见失真与避坑

> **这一篇学完要搞懂：** 写论文或做实习压测对比 vLLM / SGLang / 自研优化时，最容易导致数据造假或被面试官一眼戳穿的 4 个坑。

## 1. 最致命的 4 个压测失真陷阱

| 常见踩坑操作 | 会导致什么假数据 | 正确做法 |
| :--- | :--- | :--- |
| **1. 用同一条固定 Prompt 重复发 1000 次** | vLLM APC / SGLang RadixAttention **100% 命中 Prefix Cache**，Prefill 计算几乎归零，TTFT 虚低 10 倍！ | 测非缓存性能时给每条 Prompt 加**随机前缀或用多样化数据集**（或显式关闭 Prefix Caching）；测缓存性能时明确报告命中率 |
| **2. 不做 Warmup 直接计时** | 第 1~2 轮混入了 `torch.compile` 编译、CUDA Graph 捕获、显存池首次分配，P99 严重失真 | 先跑 5~10 条预热请求完成编译和 Graph 捕获，再开始正式采集 |
| **3. 未设 `ignore_eos=True` 做定长压测** | 不同引擎/随机种子下模型提前吐出 `<eos>` 结束生成，实际输出长度不一样，吞吐完全不可比 | 对比引擎纯系统性能时固定 `input_len` / `output_len` 并开启 `ignore_eos=True`（或固定随机种子 + `temperature=0`） |
| **4. 跨引擎对比时默认配置不一致** | 比如引擎 A 默认开了 FP8 KV / Chunked Prefill / 更大 `gpu_memory_utilization`，引擎 B 没开，变成比配置而非比架构 | 表格明确列出：**硬件型号、驱动/CUDA/引擎版本、精度、TP/EP、`max_num_batched_tokens`、显存利用率、是否开 APC/CUDA Graph** |

## 2. 最小复现规范（面试讲实验最有说服力）

每次做完真机压测，顺手记录一份 5 行配置清单：
```text
Hardware: 4x H100 80GB SXM (NVLink), CUDA 12.4
Engine:   vLLM v0.x (V1), TP=4, BF16, gpu_memory_utilization=0.90, APC=off
Workload: ShareGPT / Random(in=2048, out=512, ignore_eos=True), Poisson QPS=2..12
Metrics:  TTFT (P50/P99), TPOT (P50/P99), ITL (P99), Output tok/s, Goodput
```

## 3. 合上笔记自测

- [ ] 如果面试官质疑你“为什么你的 TTFT 测出来只有 20ms，是不是 Prefix Cache 命中了”，你应该怎么排查和反驳？
- [ ] 在做固定输入输出长度（如 2048→512）系统压测时，为什么要开启 `ignore_eos=True`？
