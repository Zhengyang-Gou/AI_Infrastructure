# 02 · 离线推理流程编排

## 1. 核心问题与设计动机

离线推理常一次性传入数百至数千条长短不一的 prompts，面临四个典型工程问题：输入与参数单条/批量形态混杂、整批全部分词完再提交会让 GPU 长时间空等、提交到一半某条输入报错容易泄漏已入队请求、以及 Continuous Batching 必然导致短输出比长输出先完成而打乱顺序。

`OfflineInferenceMixin` 通过“参数浅广播对齐 + 生成器逐条渲染提交 + 异常内部 ID 全量回滚 + 按外部 ID 排序恢复”统一解决上述问题。本篇以用户批量 prompts 与参数为输入，止于调用 `LLMEngine` 的 `add_request`/`step`/`abort_request` 并返回有序结果列表；分词、参数校验与解码分属第 03、04、06 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [offline_utils.py](../../../vllm/vllm/entrypoints/offline_utils.py) | `OfflineInferenceMixin` | `_run_completion`、`_add_completion_requests`、`_render_and_add_requests`、`_add_request`、`_run_engine` |
| [preprocess.py](../../../vllm/vllm/renderers/inputs/preprocess.py) | `prompt_to_seq` | 将单条字符串/字典/Token 列表统一包装为请求序列 |

| 状态变量 | 生命周期与用途 |
| --- | --- |
| `self.request_counter` | 跨调用递增，分配 `"0"`、`"1"` 等外部数字字符串 ID，支撑最终排序 |
| `added_request_ids` | 单次提交期局部变量，保存已成功的**内部 ID**，用于异常整体回滚 |
| `RequestOutputKind.FINAL_ONLY` | 离线提交前写入采样参数，禁止中间 step 构造无用用户结果对象 |
| `outputs` | 单次 `_run_engine` 收集列表，仅吸纳 `output.finished` 的最终结果 |

## 3. 主干机制与关键代码

### 3.1 用浅广播对齐参数，借惰性生成器让渲染与提交逐条交替

`_run_completion()` 先调用 `_add_completion_requests()`，再用 `_run_engine()` 收集结果。对齐阶段 `prompt_to_seq` 与 `_params_to_seq` 将单条输入或单份参数归一化为等长序列（广播直接用 `[params] * num_requests` 复制引用，零深拷贝，克隆留到 `InputProcessor`）。紧接着构造**生成器表达式** `(self._preprocess_cmpl_one(p, ...) for p in seq_prompts)` 传入 `_render_and_add_requests()`，使消费循环每渲染完一条就立刻调用 `_add_request()` 投入引擎，无需等待整批分词结束。

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_add_request
# 源码范围：L559–L571（连续节选）
if isinstance(params, SamplingParams):
    # We only care about the final output
    params.output_kind = RequestOutputKind.FINAL_ONLY

request_id = str(next(self.request_counter))

return self.llm_engine.add_request(
    request_id,
    prompt,
    params,
    lora_request=lora_request,
    priority=priority,
)
```

### 3.2 记录每次返回的内部 ID，中途任意失败即全量回滚

`_render_and_add_requests()` 遍历生成器，把每次 `self._add_request()` 返回的**内部请求 ID** 追加到 `added_request_ids`。如果第 `k` 条在渲染或参数校验中抛异常，`except` 分支立即以 `internal=True` 批量撤销前 `k-1` 条已入队请求，防止僵尸请求滞留核心消耗显存与算力，随后重抛原异常。

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_render_and_add_requests
# 源码范围：L544–L550（连续节选）
        added_request_ids.append(request_id)
except Exception as e:
    if added_request_ids:
        self.llm_engine.abort_request(added_request_ids, internal=True)
    raise e

return added_request_ids
```

### 3.3 收集循环只看引擎未完成状态，结束后按整型外部 ID 恢复顺序

`_run_engine()` 持续循环直到 `has_unfinished_requests()` 为假：每轮调用 `LLMEngine.step()`，仅收集 `output.finished` 的完成项（进度条按完成 token 动态估算吞吐）。全部收齐后，因为输出处理已把 `output.request_id` 还原为外部数字字符串，最终用 `sorted(outputs, key=lambda x: int(x.request_id))`（L626）恢复原始输入顺序。

```python
# 文件：vllm/entrypoints/offline_utils.py
# 类：OfflineInferenceMixin
# 函数：_run_engine
# 源码范围：L594–L599（连续节选）
while self.llm_engine.has_unfinished_requests():
    step_outputs = self.llm_engine.step()
    for output in step_outputs:
        assert isinstance(output, output_type)
        if output.finished:
            outputs.append(output)  # type: ignore[arg-type]
```

## 4. 容易误解的点

- **`_add_request` 会就地修改调用方传入的 `SamplingParams`**：由于广播复用同一对象且未先克隆，设置 `params.output_kind = RequestOutputKind.FINAL_ONLY` 会直接改动用户手里的参数对象；若后续复用同一对象做流式推理需注意重置。
- **离线“批量提交”不等于 GPU 单次全批一起算**：这里只是把整批请求喂给引擎，每轮实际合批哪些请求完全由核心调度器依据 KV 容量与 token 预算动态决定。
- **`LLMEngine.step()` 返回空列表不表示推理已结束**：在 `FINAL_ONLY` 模式下，只要本轮没有请求恰好结束就会返回 `[]`，退出条件必须依赖 `has_unfinished_requests()`。
- **回滚用的是内部 ID，排序用的是外部 ID**：`LLMEngine.add_request` 返回内部 ID（带随机后缀）用于精准 `abort_request(..., internal=True)`；而最终 `RequestOutput.request_id` 已恢复为 `"0"`、`"1"` 外部 ID，因此可直接 `int()` 排序（仅适用于离线递增计数器）。

## 5. 性能视角与自测

- **生成器流水线让 CPU 渲染与 GPU Prefill 重叠**：在默认多进程架构下，第 1 条 prompt 刚经生成器渲染并提交，后台 `EngineCoreProc` 立刻就能开始 GPU 计算，而不必傻等全部数千条 prompt 分词完成。这一设计大幅缩短大批量离线任务的冷启动空窗和总墙钟时间。
- **强制 `FINAL_ONLY` 消除海量短命 Python 对象分配**：离线生成若每轮都为成百上千条活跃请求构造中间 `RequestOutput` 与 `CompletionOutput`，会产生巨大的对象分配和 GC 压力；推迟到完成瞬间一次性构造，把入口侧 CPU 开销降到最低。
- **单线程同步渲染在超长 Prompt 下的喂料限制**：虽然生成器启动早，但入口线程仍需同步跑完整个提交循环才会进入 `_run_engine()` 消费输出；如果某批包含极长文本或重度多模态输入，同步渲染速率慢于 GPU 消费速率时仍可能出现 GPU 欠饱和。

**自测思考：**
1. 如果把 `_add_completion_requests` 里的生成器表达式改成列表推导式 `[self._preprocess_cmpl_one(...) for ...]`，在多进程离线推理 10,000 条长 Prompt 时会对 GPU 利用率曲线造成什么影响？
2. 为什么 `_render_and_add_requests` 异常回滚时必须传 `internal=True`，而末尾 `_run_engine` 排序时却能直接对 `output.request_id` 调用 `int()`？
3. 在 `_run_engine` 中，`FINAL_ONLY` 已经保证只返回完成结果，为什么源码依然保留 `if output.finished:` 判断？

<details>
<summary>参考答案</summary>

1. **出现明显的前期 GPU 零利用率空窗**：列表推导式会强制先把 10,000 条长 Prompt 全部在 CPU 上串行 tokenize 完，期间核心进程收不到任何请求、GPU 长时间闲置在 0%，直到预处理全部结束才突然涌入；而生成器表达式让第 1 条渲染完立刻入队，后台核心马上开始 GPU Prefill，与剩余 9,999 条的 CPU 渲染重叠。
2. **内外 ID 所处边界不同**：`LLMEngine.add_request()` 返回并记入 `added_request_ids` 的是带 8 位随机后缀的**内部 ID**，因此回滚必须传 `internal=True` 跳过外部 ID 映射；而最终 `RequestOutput.request_id` 在输出阶段已还原为离线计数器分配的外部数字字符串（`"0"`, `"1"`, ...），所以可直接 `int()` 排序。
3. **防御性契约与复用兼容**：`_run_engine` 是通用收集循环（也服务于 `wait_for_completion` 或可能绕过 `_add_request`、未设 `FINAL_ONLY` 的其他提交方式），加上 `if output.finished:` 确保即使收到中间态 `RequestOutput` 也不会重复收入最终结果列表。

</details>

[章节目录](../README.md) · [上一篇：LLM 与初始化](01-LLM-and-Initialization.md) · [下一篇：Renderer 与输入表示](03-Renderer-and-EngineInput.md)
