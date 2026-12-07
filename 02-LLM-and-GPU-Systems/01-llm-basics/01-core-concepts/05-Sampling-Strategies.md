---
module: 02-LLM-and-GPU-Systems
submodule: 01-llm-basics
topic: 01-core-concepts
done: false
---

# 05 · Sampling 采样策略与执行链路

> **这一篇学完要搞懂：** `Temperature / Top-k / Top-p / Min-p` 和惩罚项在推理引擎里的真实执行顺序，以及哪些采样选项会悄悄拖慢高并发 Serving 性能。

## 1. 先看一个具体问题

模型最后一层的 LM Head 只输出一个 `[B, Vocab]` 的原始打分向量 `logits`（如 15 万维）。两个高频工程坑：
1. 为什么传 `temperature=0` 不会触发除以零崩溃？
2. 为什么同样跑 Llama-8B，客户把 `top_p`、`logprobs=5`、`n=4` 或 JSON Schema 约束全打开后，Decode 延迟突然明显变慢？

## 2. 它是怎么工作的？（以 vLLM V1 Sampler 真实流水线为例）

```text
raw logits [B, V] ─▶ 转 FP32 ─▶ 禁用词/白名单约束 ─▶ Repetition / Frequency / Presence 惩罚
    ─▶ 若全 Batch 均为 Greedy (T=0)：直接 argmax 提前返回！(最快路径)
    ─▶ 除以 Temperature ─▶ Min-p ─▶ Top-k / Top-p 截断过滤 ─▶ 按分布随机采样 ─▶ 返回 token_id (+ logprobs)
```

- **顺序不可乱**：`Temperature` 改变概率分布尖锐度，会直接影响 `Top-p` 保留的候选数量；而 `Top-k` 只看排名，不受正温度缩放影响。
- **`temperature = 0`**：数学上除零无定义，工程实现直接走特判分支 `argmax(logits)`（无需算 Softmax）。

## 3. 核心采样与惩罚策略对比

| 策略 | 作用机制 | 核心特点与适用场景 |
| :--- | :--- | :--- |
| **Greedy (`T=0`)** | 直接 `argmax(z)` | 最快、确定性最高；适合抽取、分类、工具调用，但易重复 |
| **Temperature (`T`)** | `softmax(z / T)` | `T<1` 更尖锐保守，`T>1` 更平坦发散；**不删候选，只改相对概率** |
| **Top-k** | 固定只留分数最高的 `k` 个 | 简单，但无法自适应分布形状（确定时留太多、不确定时留太少） |
| **Top-p (Nucleus)** | 排序后留累计概率首次 `≥ p` 的最小集合 | **自适应候选数量**，通用对话标配（但需全词表排序/扫描） |
| **Min-p** | 仅留 `p_i ≥ min_p × max(p)` | 相对最高概率设门槛，绝不误删最高概率词 |
| **Presence / Frequency Penalty** | 出现过扣固定值 / 按出现次数线性扣分 | 抑制复读机；与乘性 `repetition_penalty` 机制不同，勿叠加过大 |
| **Beam Search vs `n > 1`** | 候选互相竞争裁剪 vs 独立并行采样 | 两者都会倍增活跃序列数与 KV Cache 占用，降低系统并发上限 |

## 4. 两个必须知道的工程真相

1. **固定 `seed` 不等于跨环境绝对复现**：Batch 大小/拼批顺序变化、并行归约顺序、浮点误差和 Kernel 切换都可能改变临界 Token 排名。
2. **哪些采样参数最吃性能**：`Top-p`（大词表排序）、返回大量 `logprobs`、`n > 1` / Beam Search（多倍 KV 占用）、复杂正则/JSON **Structured Output**（CPU 侧有限状态机生成 15 万维掩码，需优化避免阻塞 GPU）。

## 5. 合上笔记自测

- [ ] 为什么 Greedy Decoding 不需要先做 Softmax，直接 `argmax(logits)` 就等价？
- [ ] `Top-p` 为什么比固定 `Top-k` 更自适应？它带来什么额外的 GPU 计算开销？
- [ ] 为什么同样固定了 `seed=42`，单请求跑出的结果和并发 Batch=32 时跑出的结果偶尔会不一样？
