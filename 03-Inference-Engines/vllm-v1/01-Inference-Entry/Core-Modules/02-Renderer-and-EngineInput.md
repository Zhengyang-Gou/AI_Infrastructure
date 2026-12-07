---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 01-Inference-Entry
done: false
---

# 02 · Renderer 与输入表示

## 1. 核心问题与设计动机

用户输入形式高度碎片化：纯文本字符串、已分词的 Token ID 列表、带多模态数据的字典、词嵌入向量，以及 encoder-decoder 双侧输入。如果把这些形态差异留到调度或执行层，核心逻辑将被大量条件分支污染，且耗时可观的文本分词与多模态预处理也会挤占核心进程 CPU。

`BaseRenderer` 作为输入处理的第一道统一边界，负责把任意 `PromptType` 转换为带类型标签和时间戳的标准化 `EngineInput`。本篇以单条用户 Prompt 为输入，止于产出 `EngineInput`；批量编排归第 01 篇，长度/参数校验与核心请求封装归第 03 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [preprocess.py](../../../../repos/vllm/vllm/renderers/inputs/preprocess.py) | `parse_model_prompt` | 按模型架构将字符串/整数列表/字典归一化为 `DictPrompt` |
| [renderers/base.py](../../../../repos/vllm/vllm/renderers/base.py) | `BaseRenderer` | `render_cmpl`、`_tokenize_singleton_prompt`、`_tokenize_prompt`、`_process_tokens`、`process_for_engine` |
| [inputs/engine.py](../../../../repos/vllm/vllm/inputs/engine.py) | `EngineInput`、`TokensInput` | 带 `type` 标识的标准化引擎输入类型契约 |

| 输入表示演变 | 形态与承载字段 |
| --- | --- |
| `PromptType` | 用户原始输入（如 `"Hello"`、Token 列表或字典） |
| `TextPrompt` / `TokensPrompt` | 解析后的标准字典，分别携带 `prompt` 文本或 `prompt_token_ids` |
| `TokensInput`（`EngineInput` 之一） | 带 `type="token"`、`prompt_token_ids`、`arrival_time` 及可选原文/`cache_salt`/偏移量的引擎输入 |

## 3. 主干机制与关键代码

### 3.1 render_cmpl 用“打点 → 渲染 → 分词 → 封装”四步收敛异构输入

离线主线通过 `_preprocess_cmpl_one` 复用 `_preprocess_cmpl`：先用 `parse_model_prompt` 将字符串转为 `TextPrompt`、整数列表转为 `TokensPrompt`，派生覆盖后的 `TokenizeParams`，再进入 `BaseRenderer.render_cmpl()`。该方法一进门便记录 `arrival_time`，随后顺序执行 `render_prompts`、`tokenize_prompts`、合并 `prompt_extras`，最后经 `process_for_engine` 封装为 `EngineInput` 并写入到达时间。

```python
# 文件：vllm/renderers/base.py
# 类：BaseRenderer
# 函数：render_cmpl
# 源码范围：L993–L1006（连续节选）
arrival_time = time.time()

if tok_params is None:
    tok_params = self.default_cmpl_tok_params

dict_prompts = self.render_prompts(prompts)
tok_prompts = self.tokenize_prompts(dict_prompts, tok_params)

self._apply_prompt_extras(tok_prompts, prompt_extras)

return [
    self.process_for_engine(prompt, arrival_time, skip_mm_cache=skip_mm_cache)
    for prompt in tok_prompts
]
```

### 3.2 文本编码按需计算字符偏移，传入已有 Token IDs 仅跳过编码不跳过后处理

在 `_tokenize_singleton_prompt()` 中，只有既缺少 `prompt_token_ids` 又缺少 `prompt_embeds` 时，才会调用 `_tokenize_prompt()` 执行编码；且昂贵的 `return_offsets_mapping` 仅在 `_wants_offsets` 为真时才开启。若用户直接传入 Token IDs，虽跳过了文本编码，但仍会视配置执行反向解码（`needs_detokenization`）和 `apply_post_tokenization` 钩子。

```python
# 文件：vllm/renderers/base.py
# 类：BaseRenderer
# 函数：_tokenize_prompt
# 源码范围：L477–L487（连续节选）
tokenizer = self.get_tokenizer()
want_offsets = self._wants_offsets(prompt, params)
kwargs = params.get_encode_kwargs()
if want_offsets:
    kwargs = {**kwargs, "return_offsets_mapping": True}
encoding = tokenizer(prompt["prompt"], **kwargs)
return self._build_tokens_prompt(
    encoding["input_ids"],
    prompt,
    offset_mapping=encoding["offset_mapping"] if want_offsets else None,
)
```

```python
# 文件：vllm/renderers/base.py
# 类：BaseRenderer
# 函数：_tokenize_singleton_prompt
# 源码范围：L530–L536（连续节选）
if params.needs_detokenization and "prompt" not in prompt:
    if "prompt_token_ids" not in prompt:
        raise RuntimeError("Cannot run detokenization on embeddings")

    prompt = self._detokenize_prompt(prompt)  # type: ignore[arg-type]

return params.apply_post_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]
```

### 3.3 封装阶段按多模态分支分流，并透传前缀隔离与偏移元数据

进入 `process_for_engine` → `_process_tokens` 后，含 `multi_modal_data` 的请求走 `_process_multimodal`，纯文本路径则构造 `TokensInput(type="token", prompt_token_ids=...)`，同时按需保留原始 `prompt`、`cache_salt`（用于前缀缓存租户隔离）及 `prompt_token_offsets`。至此，文本输入与预分词 Token 输入彻底汇合为同一接口契约。

## 4. 容易误解的点

- **`EngineInput` 不是 GPU Batch 张量**：它仍是 CPU 侧带类型标签的 Python 字典，尚未校验模型长度、未分配请求 ID，也未组装成执行张量。
- **直接传 `prompt_token_ids` ≠ 绕过整个 Renderer**：它仅跳过 `_tokenize_prompt` 的编码步骤，仍会经过 `apply_post_tokenization`、`arrival_time` 打点、类型封装，甚至在 `needs_detokenization=True` 时反向触发一次 decode。
- **`arrival_time` 包含前端分词与多模态预处理耗时**：它在进入 `render_cmpl` 时就已打点，而非请求入调度队列或上 GPU 的时刻，排查 TTFT 与排队延迟时需要把预处理耗时拆开衡量。
- **同一句可见文本在 `generate` 与 `chat` 下的 Token 序列完全不同**：`chat` 会叠加聊天模板和角色特殊 Token，直接影响 Prefill 长度、截断边界与前缀缓存命中率。

## 5. 性能视角与自测

- **为什么必须把 Tokenize 隔离在入口而不是放进核心进程**：长上下文（32K–128K）BPE/SentencePiece 分词属于纯 CPU 密集型计算，单条耗时可达数十毫秒；把它前置在入口（或在线服务的独立前端/线程池），才能避免阻塞核心进程的 GPU 调度循环。
- **预分词 `prompt_token_ids` 的性能收益与陷阱**：在多轮对话前缀拼接、离线压测或上游网关已分词的场景下，直接传入 `prompt_token_ids` 可完全省去重复编码开销；但若误开 `needs_detokenization` 反而会触发一次多余的 `tokenizer.decode()`。
- **按需开启 `return_offsets_mapping` 规避无谓开销**：计算每个 token 对应的原字符起止偏移会显著拖慢分词速度并额外分配大量元组列表，因此仅在显式需要时才打开。

**自测思考：**
1. 如果在线服务中用户传入一条 64K 长度的纯文本，记录在 `EngineInput["arrival_time"]` 的时间戳和调度器收到该请求的时间差主要由什么组成？
2. 为什么即使离线批量已经由上游传进来一组 `prompt_token_ids`，仍然要经过 `BaseRenderer` 而不是直接塞给 `EngineCore`？
3. 在什么场景下保留 `cache_salt` 字段对推理系统的性能或安全至关重要？

> [!note]- 参考答案
>
> 1. **前端预处理 + 校验 + IPC 排队耗时**：`arrival_time` 在进入 `render_cmpl()` 时打点，随后会经历 64K 文本的 BPE 分词（可达数十毫秒）、`EngineInput` 封装、`InputProcessor` 长度与参数校验、ZMQ 跨进程序列化传输以及核心输入线程的 `preprocess_add_request()`，最后才进入调度器队列。
>
> 2. **统一契约与必经后处理**：`BaseRenderer` 不只做分词，还负责执行 `apply_post_tokenization` 钩子、按需 `needs_detokenization` 还原原文、处理附带的多模态数据、注入 `arrival_time` 与 `type="token"` 标签封装成标准 `EngineInput`，这样下游 `InputProcessor` 和核心就无需为多种原始形态写重复分支。
>
> 3. **多租户共享集群下的前缀缓存安全隔离**：Prefix Cache 会跨请求复用相同前缀的 KV 块；在多租户服务中，如果不同租户共享缓存，攻击者可通过观测 TTFT 时延差异发起侧信道攻击探测他人的 Prompt 内容。混入租户级 `cache_salt` 进块哈希后，同租户内仍能享受前缀复用性能，跨租户则彻底隔离。

[章节目录](../README.md) · [上一篇：LLM 初始化与离线推理编排](01-LLM-and-Offline-Flow.md) · [下一篇：InputProcessor 与请求构造](03-InputProcessor-and-EngineCoreRequest.md)
