---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 01-Inference-Entry
done: false
---

# 05 · 输出处理与文本还原

## 1. 核心问题与设计动机

核心每轮只回传极简的整数增量 `new_token_ids`，入口必须将其还原为无乱码的 UTF-8 文本、检测可能跨 token 拼接形成的停止字符串、按 `CUMULATIVE`/`DELTA`/`FINAL_ONLY` 组装用户结果并还原外部 ID。如果每生成一个 token 都对整段历史重跑全量 `tokenizer.decode()` 并从头扫一遍停止字符串，单请求 CPU 复杂度将恶化为 $O(L^2)$，高并发长文本输出会直接把前端 CPU 打满。

`OutputProcessor` 与 `IncrementalDetokenizer` 通过每请求维护 `RequestState`、流式状态机增量解码与窗口化停止串匹配化解这一瓶颈。本篇以 `EngineCoreOutputs` 为输入，止于交出 `RequestOutput` 与待取消内部 ID `reqs_to_abort`；采样算法、核心判停与 KV 回收分属 08、03、04。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [output_processor.py](../../../../repos/vllm/vllm/v1/engine/output_processor.py) | `OutputProcessor`、`RequestState` | 管理请求索引、推进解码与 logprobs、构造 `RequestOutput` 与完成清理 |
| [detokenizer.py](../../../../repos/vllm/vllm/v1/engine/detokenizer.py) | `BaseIncrementalDetokenizer`、`FastIncrementalDetokenizer`、`check_stop_strings` | $O(1)$ 增量解码、后缀缓冲与窗口化停止串检查 |
| [outputs.py](../../../../repos/vllm/vllm/outputs.py) | `RequestOutput`、`CompletionOutput` | 面向用户的请求结果与单个候选输出结构 |

| 关键状态 | 作用 |
| --- | --- |
| `request_states` / `external_req_ids` | 内部 ID → `RequestState` 主索引，以及外部 ID → 内部 ID 列表的双向映射 |
| `detokenizer` | 保存已生成 `token_ids`、累计 `output_text` 与 Rust `DecodeStream` 状态 |
| `stop_buffer_length` | 流式输出尾部暂存字符数（`max(len(s) for s in stop) - 1`），防泄漏半截停止串 |
| `output_kind` / `stream_interval` | 控制交付形态（累计/增量/仅最终）与流式节流间隔 |

## 3. 主干机制与关键代码

### 3.1 为什么增量解码不能每轮全量 decode，而是用状态机逐 token 推进

提交时 `OutputProcessor.add_request()` 建立 `RequestState` 并按 tokenizer 能力构造解码器。快速路径 `FastIncrementalDetokenizer` 在初始化时用 `prompt_token_ids` 预热 Rust `tokenizers.decoders.DecodeStream`（L184–L187），之后每轮 `update()` 只对新增 `new_token_ids` 逐个调用 `decode_next()`（内部 `stream.step()`）做 $O(1)$ 增量拼接，既避免 $O(L^2)$ 重复解码，又能正确处理跨 token 的多字节 UTF-8 与 BPE 前导空格。

```python
# 文件：vllm/v1/engine/detokenizer.py
# 类：BaseIncrementalDetokenizer
# 函数：update
# 源码范围：L117–L128（连续节选）
stop_check_offset = len(self.output_text)
for new_token_id in new_token_ids:
    self.token_ids.append(new_token_id)
    self.output_text += self.decode_next(new_token_id)
    # Support min_tokens, see https://github.com/vllm-project/vllm/pull/22014
    if self.min_tokens and self.num_output_tokens() <= self.min_tokens:
        stop_check_offset = len(self.output_text)

if skipped_stop_token_id is not None:
    # Cleanup after skipping detokenization.
    self.token_ids.append(skipped_stop_token_id)
```

### 3.2 停止字符串检查只扫新增边界窗口，并用后缀缓冲防止流式提前吐出

停止字符串可能跨越多个 token 边界，但已经检查过的历史前缀不必重扫。`check_stop_strings()` 从负偏移 `1 - new_char_count - len(stop_str)` 开始向后查找，当单步新增多 token 命中多个停止串时优先选**最早结束**者（同结束位置按列表顺序），再依据 `include_stop_str_in_output` 决定截断位置。流式交付时，`get_next_output_text()` 在未结束前扣留末尾 `stop_buffer_length` 个字符，确保未凑齐的停止串片段不会提前发给客户端。

```python
# 文件：vllm/v1/engine/detokenizer.py
# 类：无（模块级函数）
# 函数：check_stop_strings
# 源码范围：L337–L349（连续节选）
for stop_str in stop:
    stop_string_len = len(stop_str)
    # Avoid searching already-searched text.
    stop_index = output_text.find(stop_str, 1 - new_char_count - stop_string_len)
    if stop_index == -1:
        continue

    # Prefer the stop string that completes earliest in the text.
    end = stop_index + stop_string_len
    if end < best_end:
        best_stop_str = stop_str
        best_stop_index = stop_index
        best_end = end
```

### 3.3 FINAL_ONLY 只推迟对象构造不跳过解码，入口判停必须回传核心取消

`process_outputs()` 对每条增量先查 `request_states`（已被取消的迟到输出直接跳过），随后无论输出模式为何都执行增量解码、停止串检查与 logprobs 更新；只是 `make_request_output()` 在 `FINAL_ONLY` 且未完成时直接返回 `None`。请求一旦结束，恢复 `external_req_id` 构造最终 `RequestOutput`，经 `_finish_request()` 清理入口三张索引表；若核心尚未标记 `finished`（即由入口停止串触发结束），便将内部 ID 写入 `reqs_to_abort` 通知核心早停。

```python
# 文件：vllm/v1/engine/output_processor.py
# 类：OutputProcessor
# 函数：process_outputs
# 源码范围：L687–L699（连续节选）
if finish_reason is not None:
    if req_state.streaming_input:
        if req_state.input_chunk_queue:
            update = req_state.input_chunk_queue.popleft()
            req_state.apply_streaming_update(update)
        else:
            req_state.input_chunk_queue = None
    else:
        self._finish_request(req_state)
        if not engine_core_output.finished:
            # If req not finished in EngineCore, but Detokenizer
            # detected stop string, abort needed in EngineCore.
            reqs_to_abort.append(req_id)
```

## 4. 避坑点与跨轮停止字符串推演

设 `stop=["<END>"]`（长 5，`stop_buffer_length = 4`）、`include_stop_str_in_output=False`：

```text
第 1 轮增量解码后 output_text = "答案<EN"（长 5）
  → 窗口未命中 "<END>"；若为流式模式，因扣留末尾 4 字符仅安全吐出 "答"，"案<EN" 被缓冲
第 2 轮增量追加 "D>" 后 output_text = "答案<END>"（new_char_count = 2）
  → 窗口从 1 - 2 - 5 = -6（即 "案<END>"）起搜索命中，截断 output_text 为 "答案"
  → 标记 FinishReason.STOP，清理入口状态，并将内部 ID 加入 reqs_to_abort 通知核心中止
```

**容易误解的点：**
- **`include_stop_str_in_output=False` 只截断展示文本，不删除 `token_ids`**：停止 token 依然会被保留在 `detokenizer.token_ids` 中（包括 L125–L127 的 `skipped_stop_token_id`）。
- **`FINAL_ONLY` 不会跳过中间轮次的增量解码**：只要配置了停止字符串，就必须每轮解码判停以便尽早中止核心；且 `min_tokens` 未达标前停止检查窗口会被推移跳过（L122–L123）。
- **入口状态清理 ≠ GPU KV 回收**：`_finish_request()` 只移除前端状态表与 ID 映射，GPU 块引用由核心处理完成或收到 `reqs_to_abort` 后释放。

## 5. 性能视角与自测

- **增量解码将反分词复杂度从 $O(L^2)$ 降至 $O(L)$**：生成 4096 token 若每步全量 decode，累计处理约 800 万次 token；`FastIncrementalDetokenizer` 依托 Rust `DecodeStream` 将单步解码压至 $O(1)$，并在 `detokenize=False` 时彻底退化为纯列表追加，释放入口 CPU。
- **边界窗口检索 + `stream_interval` 节流控制前端尾延迟**：`1 - new_char_count - len(stop_str)` 使每步停止串扫描只覆盖固定小窗口而非整篇长文；高并发流式场景还可通过 `stream_interval > 1` 合并多步 token 再封装 `RequestOutput`，削减对象创建与网络发送频次。
- **为什么停止字符串不能下沉到核心进程**：停止串判定依赖完整解码后的 Unicode 字符串（可能跨 BPE token 切分），若移入核心就必须把 tokenizer 与重型字符串处理搬回核心进程，直接抵消 01↔02 进程隔离带来的 GIL 与 GPU 喂料收益。

**自测思考：**
1. 如果一个请求配置了 `stop=["\n\n### END ###"]`（长度 13）且 `include_stop_str_in_output=False`，在流式（`DELTA`）场景下用户体感上的首字输出延迟（TTFT）会受到什么影响？
2. `check_stop_strings()` 中搜索起点为什么精确写为 `1 - new_char_count - stop_string_len`，而不是 `-new_char_count`？
3. 在什么场景下设置 `SamplingParams(detokenize=False)` 能带来可观的系统吞吐提升？

> [!note]- 参考答案
>
> 1. **体感 TTFT 被明显拉长**：`stop_buffer_length = 13 - 1 = 12`，在请求未结束前 `get_next_output_text()` 会持续扣留末尾 12 个字符以防提前吐出半截停止串。也就是说，直到累计解码文本超过 12 个字符（往往需要连续生成好几个 token），客户端才会收到第一个非空增量，体感首字延迟显著增加。
>
> 2. **必须覆盖跨边界拼接的最长旧后缀**：一个长为 $M$（`stop_string_len`）的停止串如果恰好由本次新增的 `new_char_count` 个字符收尾，它最早可能从新字符前面 $M - 1$ 个历史字符处就开始了。因此搜索起点必须回退 `new_char_count + stop_string_len - 1`（即负索引 `1 - new_char_count - stop_string_len`）；若只从 `-new_char_count` 找，会漏掉所有跨轮次拼接而成的停止串。
>
> 3. **上游只需 Token ID 或极高并发吞吐场景**：如强化学习（RLHF/GRPO）Rollout 采样、离线评测只比较 token IDs、或前端网关统一做批量反分词时，设 `detokenize=False` 会让 `RequestState` 跳过文本解码器与字符串拼接，显著削减入口进程 CPU 与 GC 压力。

[章节目录](../README.md) · [上一篇：LLMEngine 与核心边界](04-LLMEngine-and-Core-Boundary.md) · [回到整体框架](../Overview.md) · [下一章：Engine Core](../../02-Engine-Core/README.md)
