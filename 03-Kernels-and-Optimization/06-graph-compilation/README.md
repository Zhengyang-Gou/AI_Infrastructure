# 06 · 图编译进阶（待补充）

> 占位目录：在 [02/04-pytorch-runtime/02-Torch-Compile-and-Fusion](../../02-LLM-and-Hardware/02-gpu-and-runtime/04-pytorch-runtime/02-Torch-Compile-and-Fusion.md)（Dynamo / Guard / Graph Break / Inductor 基础）之上，聚焦**推理引擎级的自定义图改写 Pass 与跨编译器框架对比**，不重复基础概念。

## 规划方向

- vLLM 自定义 FX Graph Pass：模式匹配与自定义融合替换（`RMSNorm + Quant`、`AllReduce + RMSNorm`、`Splitting Ops` 切图实现）
- 动态 Shape 符号推导（`SymInt`）与磁盘编译缓存工程实践
- 跨编译器生态横向对比：TorchInductor vs TensorRT vs TVM / XLA（静态编译 vs JIT 编译权衡）

---

[上一节：05 · CUTLASS、FlashInfer 与自定义融合算子](../05-cutlass-and-fused-kernels/README.md) · [返回 03 · Kernels & Optimization](../README.md)
