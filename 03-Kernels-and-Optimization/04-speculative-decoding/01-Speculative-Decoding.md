---
module: 03-Kernels-and-Optimization
submodule: 04-speculative-decoding
topic: 04-speculative-decoding
done: false
---

# 01 · 投机采样（Speculative Decoding）原理与无损证明

> **这一篇学完要搞懂：** 投机采样为什么能在 Roofline 上白嫖富余算力提速 Decode、**Rejection Sampling 如何从数学上保证输出分布 100% 无损**，以及它给推理引擎调度和 KV Cache 带来了哪两个必须处理的麻烦。

## 1. 先看一个具体问题

H100 跑 70B FP16 单并发 Decode（Batch=1）：算术强度只有 **1 FLOPs/Byte**（硬件拐点是 295！），每从 HBM 把 140GB 权重搬一遍进芯片只算 1 个 Token，99% 的 Tensor Core 算力都在发呆。既然搬一遍权重顺带算 1 个 Token 和顺带算 5 个 Token **几乎花一样的时间**，能不能先廉价猜出 $k=4$ 个草稿 Token，再让大模型 **1 次前向同时验证 5 个位置**？

## 2. 它是怎么工作的？（Draft → Verify → Rejection Sampling）

```text
步骤 1 (Draft):  廉价草稿模型 q 连续猜出 k=4 个草稿: [t1, t2, t3, t4]，并记录分布 q(t_i)
步骤 2 (Verify): 大模型 p 将 [cur, t1, t2, t3, t4] 拼成长度 5 一次前向，并行产出 5 组精确分布 p_0..p_4
步骤 3 (Accept/Reject): 从左到右依次检验 t1..t4:
   - 以概率 min(1, p(t_i) / q(t_i)) 接受 t_i；
   - 一旦在第 i 个被拒绝: 丢弃 t_i..t_4，从修正分布 p'(x) = norm(max(0, p(x) - q(x))) 补采 1 个正确 Token，结束本轮！
   - 若 4 个全接受: 顺手用多算出来的第 5 组分布 p_4 再白赚 1 个 Token（一轮最多产 k+1 = 5 个！）
```

### 2.1 三行证明：为什么输出分布与原大模型 $p(x)$ 100% 数学等价？

对于词表里任意候选 Token $x$，最终输出 $x$ 只有两条互斥路径：**草稿猜中 $x$ 且被接受**，或 **前面猜别的被拒后从残差分布 $p'(x)$ 补采到 $x$**：

1. 若 $p(x) \le q(x)$：接受概率为 $\frac{p(x)}{q(x)}$，残差 $\max(0, p(x)-q(x))=0$ → 产出 $x$ 总概率 $= q(x)\cdot\frac{p(x)}{q(x)} + 0 = \mathbf{p(x)}$。
2. 若 $p(x) > q(x)$：接受概率为 $1$（贡献 $q(x)$），剩余 $p(x) - q(x)$ 恰好由拒绝分支按归一化残差分布补齐 → 总概率 $= q(x) + (p(x) - q(x)) = \mathbf{p(x)}$！

*(注：Greedy `T=0` 下退化为更简单的精确比对：`t_i == argmax(p)` 即接受，否则换用 `argmax(p)` 截断。)*

## 3. 推理引擎落地的 3 个核心权衡与麻烦

| 工程维度 | 具体影响 | 应对策略 |
| :--- | :--- | :--- |
| **1. KV Cache 预留与回滚** | Verify 前必须按 $k+1$ 个 Token 写入 KV；一旦第 2 个被拒，第 2/3/4 号草稿写入的 KV 槽位立刻作废 | 必须回滚 `seq_len` 与尾块占用计数，防止无效草稿 KV 泄漏 |
| **2. 高并发 Roofline 反转（必考！）** | 投机采样本质是**拿富余算力换访存延迟**；当 Batch 大到接近 Compute Bound 时，再塞 $k+1$ 倍 Token 进去验证，算力反成瓶颈、**吞吐不升反降** | 根据当前 Batch 大小**动态自适应开关**或缩小草稿步数 $k$ |
| **3. 吞吐增益上限估算** | 设平均接受长度 $\tau$、草稿相对大模型单步成本 $c$，理论加速比 $\approx \frac{\tau + 1}{1 + k \cdot c}$ | 接受率越高（代码/摘要/确定性任务）、Draft 越轻，加速越显著 |

## 4. 合上笔记自测

- [ ] 如果一次猜了 $k=4$ 个草稿 Token 且全部验证通过，这一轮一共给用户返回了几个新 Token？（答：5 个，4 个草稿 + 大模型第 5 位置额外吐出的 1 个）
- [ ] 当某候选词满足 $p(x) < q(x)$ 时，Rejection Sampling 怎么保证它不会因为草稿模型过度偏爱而被采得过多？
- [ ] 用 Roofline 模型解释：为什么线上高并发大 Batch 场景下，开启投机采样反而可能让总吞吐下降？
