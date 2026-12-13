---
module: 03-Kernels-and-Optimization
submodule: 04-speculative-decoding
topic: 04-speculative-decoding
done: false
---

# 02 · 从独立小模型到 EAGLE 与 DeepSeek MTP

> **这一篇学完要搞懂：** 为什么工业界逐渐放弃部署「独立的 Draft 小模型」，转向 **N-gram、EAGLE 与 DeepSeek MTP（Multi-Token Prediction）** 等轻量原生投机方案。

## 1. 先看一个具体问题

最早期的投机采样需要同时加载一大一小两个模型（如 Llama-70B + Llama-1B），放到真实多机生产环境立刻暴露 4 个噩梦：
1. **词表必须严格一致**，很多模型家族根本没有配套的同词表 1B 小模型；
2. **双份 KV Cache 管理**，调度器、Prefix Cache、PD 分离传输都要同时维护大小两套块池；
3. **小模型太笨接受率低，小模型太大又拖慢 Draft 延迟**（Draft 自己串行跑 4 步也是开销）。

## 2. 工业界主流轻量方案演进

### 2.1 N-gram / Prompt Lookup（零模型成本）
- **机制**：不跑任何神经网络，直接拿最后 2~4 个生成 Token 去 Prompt 历史里做子串匹配，命中就把紧跟着的 $k$ 个词直接当草稿送去 Verify！
- **杀手级场景**：代码局部编辑、RAG 文档摘抄、多轮重复改写（零额外显存，接受率极高）。

### 2.2 EAGLE / EAGLE-3 与 DeepSeek MTP 的统一核心数据流

两者之所以接受率远高于独立小模型、且额外显存不到 3%，本质在于**把主干大模型已经算好的高层语义特征（Hidden State $h_t$）直接喂给 1 层轻量预测头，并复用主干共享的 Embedding 与 LM Head**：

```text
主干大模型 (L 层 Transformer)
  └─▶ 产出位置 t 的最后一层 Hidden State: h_t ──┐
                                                 ├──▶ [拼接/线性投影 Fusion] ──▶ 1 层轻量 Transformer Block
刚采样的下一个 Token: tok_{t+1}                  │                                       │
  └─▶ 查主干共享 Embedding: e_{t+1} ─────────────┘                                       ▼
                                                                           复用主干共享 LM Head
                                                                                         │
                                                                                         ▼
                                                                              预测草稿 tok_{t+2}
                                                                    （把输出 h'_{t+1} 与 e_{t+2} 再循环喂回即得 tok_{t+3}...）
```

- **EAGLE / EAGLE-3（外挂轻量头，适用任意通用模型）**：
  - 独立小模型只看得到上一轮吐出来的离散 `token_id`，丢掉了大模型内部极其丰富的语义特征；**EAGLE** 在训练好主模型后，额外轻量训练 1 层 Transformer Draft Head（EAGLE-3 进一步融合主干低/中/高多层特征），显存开销不到主模型的 3%，接受率却远超独立小模型。
- **DeepSeek MTP（训练即内生的多 Token 预测模块）**：
  - 在**预训练阶段**就给主模型内建轻量 **MTP Module**（结构与上图几乎同源：RMSNorm + 线性融合 + 1 层 Transformer Block，完全共享主干 Embedding 与 LM Head），训练时同时预测 $t+1, t+2, \dots$；
  - 既是训练期增强表征的辅助目标，推理时**零额外适配直接变身原生 Draft Head**，配合 DeepSeek-V3 在低/中并发下平均接受率高达 80%+，几乎零额外显存成本把 Decode 速度拉高 1.5–1.8 倍！

## 3. 四类 Draft 方案全对比

| 方案 | 额外权重与 KV 开销 | 依赖主干 Hidden State？ | 典型适用场景 |
| :--- | :--- | :--- | :--- |
| **独立 Draft 小模型** | 高（完整小模型 + 独立 KV 池） | ❌ 仅看 `token_id` | 早期原型，工业界已逐步淘汰 |
| **N-gram / Suffix Lookup** | **零** | ❌ 查 Prompt 历史子串 | 代码修改、RAG 摘抄、长文档问答 |
| **EAGLE / EAGLE-3** | 极低（1 层轻量头，复用 LM Head） | ✅ 吃主干倒数层特征 | **通用模型（Llama/Qwen）目前最强外挂方案** |
| **DeepSeek MTP** | 极低（训练原生内建 1 层模块） | ✅ 吃主干特征 + 共享词表头 | **原生支持 MTP 的新一代大模型（DeepSeek-V3 等）** |

> **本仓库源码锚点**：见 [repos/vllm/vllm/v1/spec_decode/eagle.py](../../repos/vllm/vllm/v1/spec_decode/eagle.py)（vLLM V1 将 EAGLE 与 DeepSeek MTP 统一抽象在 `EagleProposer` 执行链路中）。

## 4. 合上笔记自测

- [ ] 相比独立的 1B Draft 小模型，为什么仅 1 层的 EAGLE / MTP 预测头反而能获得更高的草稿接受率？
- [ ] N-gram Prompt Lookup 在什么业务场景下收益极大，在纯创意写作场景下为什么几乎无效？
- [ ] DeepSeek MTP 在训练期和推理期分别起什么作用？为什么它不用为词表投影额外存一份巨大的 LM Head 权重？
