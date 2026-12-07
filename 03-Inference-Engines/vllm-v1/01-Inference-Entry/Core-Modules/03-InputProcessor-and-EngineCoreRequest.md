---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 01-Inference-Entry
done: false
---

# 03 · InputProcessor 与请求构造

## 1. 核心问题与设计动机

拿到格式规范的 `EngineInput` 并不意味着请求能安全执行：空输入、超长 Prompt、越界 Token ID、模型不支持的采样选项如果放进核心进程，不仅浪费跨进程序列化与 IPC 带宽，还可能在 GPU 侧触发难排查的运行时崩溃。同时，批量广播会令多条请求共享同一 `SamplingParams` 对象，不同客户端也可能传入重复的外部 `request_id` 导致核心状态表冲突。

`InputProcessor` 在跨过核心边界前统一完成“快速失败校验、参数克隆补全、内外 ID 解耦”。本篇以 `EngineInput` 与请求参数为输入，止于产出带内部 ID 的 `EngineCoreRequest`；状态登记与核心提交归第 04 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [input_processor.py](../../../../repos/vllm/vllm/v1/engine/input_processor.py) | `InputProcessor` | `process_inputs`、`_validate_params`、`_validate_prompt_len`、`assign_request_id` |
| [v1/engine/__init__.py](../../../../repos/vllm/vllm/v1/engine/__init__.py) | `EngineCoreRequest` | 基于 `msgspec.Struct` 的跨进程核心请求契约 |
| [sampling_params.py](../../../../repos/vllm/vllm/sampling_params.py) | `SamplingParams` | `verify`、`clone`、`update_from_generation_config`、`update_from_tokenizer` |

| `EngineCoreRequest` 关键字段 | 角色 |
| --- | --- |
| `request_id` / `external_req_id` | 经 `assign_request_id` 后分别保存防碰撞内部 ID 与原始外部 ID |
| `prompt_token_ids` / `prompt_embeds` | 经词表与长度校验后的模型输入内容 |
| `sampling_params` / `pooling_params` | 克隆隔离并补全后的请求独占执行参数 |
| `arrival_time`、`priority`、`cache_salt`、`lora_request` | 调度统计、优先级排序、前缀隔离与适配器元数据 |

## 3. 主干机制与关键代码

### 3.1 入口边界执行快速失败校验，长度检查必须为生成留出至少 1 个输出槽

`process_inputs()` 先校验任务支持与 `params.verify(...)`（结合模型、推测解码、结构化输出和词表能力）、LoRA 与 DP rank，再经平台检查和 `_validate_model_inputs` 核验词表上界与 Prompt 长度。

```python
# 文件：vllm/v1/engine/input_processor.py
# 类：InputProcessor
# 函数：_validate_params
# 源码范围：L97–L109（连续节选）
if isinstance(params, SamplingParams):
    supported_generation_tasks = [
        task for task in supported_tasks if task in GENERATION_TASKS
    ]
    if not supported_generation_tasks:
        raise VLLMValidationError("This model does not support generation")

    params.verify(
        self.model_config,
        self.speculative_config,
        self.structured_outputs_config,
        self.tokenizer,
    )
```

普通 decoder-only 生成任务在 `_validate_prompt_len`（L396–L441）中的边界规则非常明确：

| `prompt_len` 条件 | 校验结果 | 原因 |
| --- | --- | --- |
| `== 0` | 拒绝 | decoder 输入不能为空 |
| `> max_model_len` | 拒绝 | 超出模型上下文上限 |
| `== max_model_len`（生成任务） | 拒绝 | 无剩余位置生成至少 1 个输出 token |
| `0 < len < max_model_len` | 通过 | 至少保留 1 个输出位置，放行 |

### 3.2 克隆参数消除请求间副作用，并将文本约束提前编译为 Token 级配置

校验通过后，`process_inputs()` 对参数执行 `clone()`，彻底切断离线广播 `[params] * N` 带来的共享引用；若 `max_tokens is None`，自动按 `max_model_len - seq_len` 补足最大可生成预算；随后结合 `generation_config` 注入 EOS/停止 token，并调用 `update_from_tokenizer` 将 `bad_words` 等文本约束转译为 token ID，最后打包成 `EngineCoreRequest`。

```python
# 文件：vllm/v1/engine/input_processor.py
# 类：InputProcessor
# 函数：process_inputs
# 源码范围：L323–L337（连续节选）
# TODO: can we avoid cloning here in multiproc case?
sampling_params = params.clone()
# If unset max tokens, then generate up to the max_model_len.
if sampling_params.max_tokens is None:
    seq_len = length_from_prompt_token_ids_or_embeds(
        prompt_token_ids, prompt_embeds
    )
    sampling_params.max_tokens = self.model_config.max_model_len - seq_len

sampling_params.update_from_generation_config(
    self.generation_config_fields,
    self.renderer.get_eos_token_id(),
)
if self.tokenizer is not None:
    sampling_params.update_from_tokenizer(self.tokenizer)
```

### 3.3 用“外部 ID + 8 位随机后缀”生成内部 ID，彻底杜绝核心状态键碰撞

静态方法 `assign_request_id()` 定义在 `InputProcessor` 上，但在 `LLMEngine.add_request()` 拿到 `EngineCoreRequest` 之后才调用：它把外部传入的 `request_id` 备份到 `external_req_id`，并给 `request_id` 拼接 8 位随机 UUID 后缀，保证核心调度表与入口状态表绝不因重复外部 ID 发生覆盖。

```python
# 文件：vllm/v1/engine/input_processor.py
# 类：InputProcessor
# 函数：assign_request_id
# 源码范围：L236–L249（连续节选）
if request.external_req_id is not None:
    raise ValueError(
        "The external_req_id field should not be set on EngineCoreRequests"
        " passed to vLLM; use the request_id field."
    )
request.external_req_id = request.request_id
if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
    logger.warning_once(
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION is set and will be "
        "removed in a future release. Duplicate externally-provided "
        "request IDs may cause failures and/or subtle correctness errors."
    )
else:
    request.request_id = f"{request.external_req_id}-{random_uuid():.8}"
```

## 4. 避坑点与预算/ID 边界推演

设 `max_model_len = 1024`，Prompt 长度 `800`，外部 `request_id = "0"`，用户设 `max_tokens = None`：

```text
校验：0 < 800 < 1024（通过） → 克隆参数 → 补齐 max_tokens = 1024 - 800 = 224
构造 EngineCoreRequest：request_id="0", external_req_id=None
LLMEngine 调用 assign_request_id：request_id="0-a1b2c3d4", external_req_id="0"
（后续核心与状态表均认 "0-a1b2c3d4"，交付 RequestOutput 时再还原为 "0"）
```

**容易误解的点：**
- **入口不拦截所有 `prompt_len + max_tokens > max_model_len`**：这里只保证 `prompt_len < max_model_len`（至少留 1 个生成槽），显式过大的 `max_tokens` 是在运行期受总长度上限截断，而非在入口一律抛错。
- **`process_inputs()` 返回时还未分配内部 ID**：`assign_request_id` 虽挂在 `InputProcessor` 上，实际调用时机在 `LLMEngine.add_request()` 中。
- **三处参数处理各司其职**：`LLM` 负责缺省时建默认对象；`OfflineInferenceMixin` 设 `FINAL_ONLY`；`InputProcessor` 负责克隆隔离与词表/配置补全。

## 5. 性能视角与自测

- **Fail-Fast 校验守住 IPC 带宽与核心主线程**：在跨进程序列化前拦下非法参数、超长文本或越界 Token，避免把注定失败的大载荷送入 ZMQ 通道与核心进程，防止异常流量干扰在线请求的 Decode 延迟。
- **在入口提前把文本约束编译成 Token ID**：`update_from_tokenizer()` 将 `bad_words` 等字符串配置一次性转译为整数 ID 列表，让核心与 GPU 采样阶段的 logits 处理保持纯数值运算，完全脱离 tokenizer 依赖。
- **多进程模式下 `params.clone()` 的可优化拷贝成本**：源码 L323 留有 `# TODO: can we avoid cloning here in multiproc case?`——多进程发送时 msgspec 序列化天然产生一份副本，深拷贝 `SamplingParams`（含复杂嵌套结构时）会带来额外前端 CPU 开销，对高 QPS 短请求场景存在进一步削减空间（`skip_clone=True` 可降级为浅拷贝）。

**自测思考：**
1. 如果在线 API 允许用户自定义 `request_id`，去掉 `assign_request_id` 的随机后缀在并发重试或重连场景下会引发什么灾难性 bug？
2. 为什么源码认为“多进程模式下或许可以省去 `params.clone()`”，而在同进程 `InprocClient` 下却绝对不能省？
3. 为什么 `prompt_len == max_model_len` 在生成任务下必须在入口立刻报错，而 `prompt_len + max_tokens > max_model_len` 却可以放行到运行期截断？

> [!note]- 参考答案
>
> 1. **状态覆盖、输出串流与误取消**：客户端超时重试常携带相同外部 `request_id`。若核心与 `OutputProcessor` 直接拿它当主键，新请求会覆盖旧请求的 `RequestState` 或触发 `Scheduler.add_request` 的重复 ID 断言失败；更糟的是，旧请求在途延迟返回的增量或取消指令会错打到新请求上。
>
> 2. **进程隔离天然带来序列化副本**：多进程下 `EngineCoreRequest` 会被 `msgspec` 编码通过 ZMQ 发往独立核心进程，核心拿到的已是反序列化后的全新对象，不再与前端共享内存；而同进程 `InprocClient` 直接把对象引用传给核心，若不克隆，广播共享或入口后续对 `SamplingParams` 的补全/修改会互相串改。
>
> 3. **零可用输出空间 vs 提前终止可能**：`prompt_len == max_model_len` 意味着连 1 个输出 token 的位置都不存在，请求绝对无法完成生成，属于必败输入应立即 Fail-Fast；而 `prompt_len + max_tokens > max_model_len` 时，模型很可能在远未触及 `max_model_len` 前就输出 EOS 或命中停止词正常结束，运行期到上限再以 `LENGTH` 截断更符合业务预期。

[章节目录](../README.md) · [上一篇：Renderer 与输入表示](02-Renderer-and-EngineInput.md) · [下一篇：LLMEngine 与核心边界](04-LLMEngine-and-Core-Boundary.md)
