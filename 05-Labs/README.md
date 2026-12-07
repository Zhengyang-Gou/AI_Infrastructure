# 05 · Labs（实操实验与代码练习）

本目录用于存放可编译、可运行的工程代码与真机实验，与 `01`–`04` 理论和源码笔记配套：

- **Infra 手撕实现与单测**：LRU / LFU、Radix Tree、线程安全队列、无锁 RingBuffer、令牌桶/漏桶、内存池等（对应 [01 · Foundations](../01-Foundations/README.md)）。
- **轻量算子与 Runtime 实验**：Triton Fused Softmax / RMSNorm、CUDA Stream / Graph、Profiling 抓取脚本（对应 [02 · LLM & GPU Systems](../02-LLM-and-GPU-Systems/README.md)）。
- **推理引擎压测与验证**：vLLM / Nano-vLLM 压测脚本、Timeline 分析复现与通信测试（对应 [03 · Inference Engines](../03-Inference-Engines/README.md) 与 [04 · Distributed & Networking](../04-Distributed-and-Networking/README.md)）。

> 建议在独立 Python / C++ 环境中运行实验，避免将模型权重、Checkpoint、日志和编译产物提交到版本控制。

---

[上一模块：04 · Distributed & Networking](../04-Distributed-and-Networking/README.md) · [项目架构文档](../ai_infra.md)
