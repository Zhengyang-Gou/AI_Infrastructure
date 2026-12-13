---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 07-Runtime-Optimizations
done: true
---

# 03 · 投机采样调度、CUDA Graph 对齐与动态 K

## 1. 核心问题与设计动机

投机采样的数学等价证明（Rejection Sampling）与草稿架构（N-gram / EAGLE / DeepSeek MTP）已归入 [03 · 投机采样与 MTP](../../../../03-Kernels-and-Optimization/04-speculative-decoding/README.md)。但把投机采样真正落地到 vLLM V1 的 `Scheduler` 中，还会撞上四个极其具体的调度与运行时难题：

1. **Lookahead 显存预留差异**：EAGLE / Draft Model / DFlash / DSpark 在验证或提议草稿时，需要比主序列额外多占多少 KV 槽位？
2. **Full CUDA Graph 形状撕裂（Uniform Decode 破坏）**：Decode 批次里所有老请求每步都在验证 `1 + K` 个 token，此时突然从 `WAITING` 新接纳一条只需算 `1` 个 token 的请求（如刚完成远端 KV 加载或前缀几乎全命中）——batch 内出现“有的请求 1 token、有的请求 `1 + K` token”，会直接令整步退化出 Full CUDA Graph！
3. **高并发 Roofline 反转**：Batch 小时算力闲置，大 `K`（如 `K=5`）收益显著；Batch 增大进入 Compute-bound 后，固定大 `K` 反而拖垮吞吐，调度器必须能按实时 batch size **动态调小或关闭 `K`**（Dynamic Speculative Decoding）。
4. **验证拒绝后的进度回滚与语法过滤**：草稿被部分拒绝时如何精确回扣 `num_computed_tokens`（以及异步下的 `num_output_placeholders`），又如何与 Structured Output 的语法校验协同？

本篇完整追踪 `Scheduler` 内部投机采样相关的全部调度分支；基础预算模型见 [03 · Scheduler](../../03-Scheduler/README.md)，异步占位见 [02 · 异步调度、输出占位与抢占 Stale Output](02-Async-Scheduling.md)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `Scheduler.__init__`（L244–L270） | 计算 `num_lookahead_tokens`、构建 `dynamic_sd_lookup` 查表 |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `schedule`（L640–L656、L881–L897、L1076–L1079、L1192–L1197） | RUNNING 草稿切分、WAITING `pad_spec_decode`、计算本步动态 `K` |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `update_from_output`（L1766–L1791）、`update_draft_token_ids`、`update_draft_token_ids_in_output` | 验收结算、拒绝回滚与草稿注入/语法过滤 |
| [utils.py (dynamic sd)](../../../../repos/vllm/vllm/v1/spec_decode/dynamic/utils.py) | `build_dynamic_sd_schedule_lookup`（L77–L148） | 将配置区间展开为 $O(1)$ 稠密数组 `dense_schedule[batch_size] -> K` |

| 关键字段 | 含义与作用 |
| --- | --- |
| `num_spec_tokens` | 配置的最大单步草稿 token 数 $K_{\max}$ |
| `num_lookahead_tokens` | 传给 `allocate_slots()` 的额外前瞻 KV 槽位数（因算法而异） |
| `request.spec_token_ids` | 挂在请求上待本步验证的草稿 token（异步模式下为 `[-1] * K` 占位） |
| `request.num_tokens_with_spec` | `num_tokens + len(spec_token_ids)`，直接并入统一进度差公式 |
| `scheduled_spec_decode_tokens` | `SchedulerOutput` 字段，记录每条请求本步实际安排验证的草稿 token 列表 |
| `dynamic_sd_lookup` | 1-indexed 稠密数组，按 `len(num_scheduled_tokens)` 在 $O(1)$ 时间内查出下一步草稿数 `num_spec_tokens_to_schedule` |

## 3. 主干机制与关键代码

### 3.1 Lookahead 槽位预留：不同投机方法对 KV 块的不同前瞻需求

并不是所有投机方案只需为当前要验证的草稿分配 KV 块。在 `Scheduler.__init__` 中，调度器根据具体算法设置 `self.num_lookahead_tokens`，并在每次调用 `kv_cache_manager.allocate_slots()` 时传入（L581、L978）：
- **N-gram / Suffix 等无模型草稿**：无需额外 KV 槽位，`num_lookahead_tokens = 0`。
- **EAGLE / Draft Model / DSpark**：除主模型验证外，草稿模型/EAGLE head 自身前向还需要写入未来最多 `num_spec_tokens` 个槽位，因此 `num_lookahead_tokens = self.num_spec_tokens`。
- **DFlash**：采用 in-fill 解码风格，需同时为上一个采样 token 加每个草稿 token 留查询位，因此 `num_lookahead_tokens = self.num_spec_tokens + 1`。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：__init__
# 源码范围：L249–L270（连续节选）
if speculative_config is not None:
    if speculative_config.num_speculative_tokens_per_batch_size:
        self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
            speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.scheduler_config.max_num_seqs,
            vllm_num_speculative_tokens=self.num_spec_tokens,
        )
    if speculative_config.use_eagle():
        self.use_eagle = True
        self.num_lookahead_tokens = self.num_spec_tokens
    if speculative_config.uses_draft_model():
        self.num_lookahead_tokens = self.num_spec_tokens
    if speculative_config.use_dflash():
        # DFlash requires an extra lookahead slot since it uses in-fill-style
        # decoding instead of standard next-token sampling, so it has a query
        # for the last sampled token plus queries for each draft token.
        self.num_lookahead_tokens = self.num_spec_tokens + 1
    if speculative_config.use_dspark():
        # DSpark drafts a block of num_spec_tokens query tokens in which the
        # anchor itself is the first prediction position (no separate bonus
        # query), so it needs exactly num_spec_tokens lookahead slots.
        self.num_lookahead_tokens = self.num_spec_tokens
```

### 3.2 RUNNING 路径的草稿预算切分：天然融入统一进度差

在 RUNNING 循环中，待算需求 `num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 已经把 `len(request.spec_token_ids)` 计入其中，并统一接受 `token_budget` 与 `max_model_len` 裁剪。分配成功后，调度器倒推出真正被放进本步预算里的草稿数量 `num_scheduled_spec_tokens`：若因预算紧张或触及 `max_model_len` 被截断，则同步切片 `spec_token_ids[:num_scheduled_spec_tokens]`，随后立刻清空 `request.spec_token_ids = []`（等待下一步重新注入或由 `AsyncScheduler` 填占位）。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L640–L656（连续节选）
# Speculative decode related.
if request.spec_token_ids:
    num_scheduled_spec_tokens = (
        num_new_tokens
        + request.num_computed_tokens
        - request.num_tokens
        - request.num_output_placeholders
    )
    if num_scheduled_spec_tokens > 0:
        spec_token_ids = request.spec_token_ids
        if len(spec_token_ids) > num_scheduled_spec_tokens:
            spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
        scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

    # New spec tokens will be set in `update_draft_token_ids` before the
    # next step when applicable.
    request.spec_token_ids = []
```

### 3.3 Full CUDA Graph 对齐：WAITING 路径的 `pad_spec_decode` 机制

在 WAITING 路径中藏着一条极其精妙的运行时优化分支（L881–L897）：

假设当前已经排好了一批纯 Decode 的 `RUNNING` 请求（`scheduled_running_reqs and not prefill_scheduled`），由于开启了固定步长投机采样（`num_spec_tokens > 0 and dynamic_sd_lookup is None`），它们本步每条都在算 **`1 + K` 个 token**——整步属于 **Uniform Decode**，可以直接命中最高效的 **Full CUDA Graph**。

此时如果队首新来的等待请求恰好只需要算 **`1` 个 token**（例如前缀缓存几乎 100% 命中，或者 PD 分离刚完成全量远端 KV 加载后退 1 token），直接放它进来会导致批次里出现 `1` 与 `1 + K` 混排，**被迫回退到非 Uniform 的 piecewise/eager 执行路径**！

vLLM V1 的解法是把这条请求的 `num_new_tokens` 主动 **padding 到 `1 + self.num_spec_tokens`**，并在接纳时塞入 `[-1] * self.num_spec_tokens` 作为哑草稿（Worker 会自然拒绝这些 `-1` 哑草稿，不影响正确性）；而如果 padding 后超出了 `token_budget` 或 `max_model_len`，则**宁可 `break` 推迟一轮也不破坏本步的 Full CUDA Graph**：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L881–L897（连续节选）
# Pad new decode requests to uniform spec decoding size to
# preserve full cudagraph for this step.
# Not for diffusion where draft tokens can't be padded.
if (
    (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
    and self.num_sampled_tokens_per_step > 0
    and num_new_tokens == 1
    and (scheduled_running_reqs and not prefill_scheduled)
):
    num_new_tokens = 1 + self.num_spec_tokens
    if (
        num_new_tokens > token_budget
        or num_computed_tokens + num_new_tokens > self.max_model_len
    ):
        # Prefer to not schedule than schedule un-padded here.
        break
    pad_spec_decode = True
```

### 3.4 Dynamic Speculative Decoding：$O(1)$ 查表按 Batch Size 动态调节 `K`

为应对 [01 · 投机采样原理与无损证明](../../../../03-Kernels-and-Optimization/04-speculative-decoding/01-Speculative-Decoding.md#3-推理引擎落地的-3-个核心权衡与麻烦) 指出的**高并发 Roofline 反转**，vLLM 允许通过 `num_speculative_tokens_per_batch_size` 配置分段区间，例如 `[(1, 16, 4), (17, 64, 2), (65, 256, 0)]`（低并发激进猜 4 个、中并发降到 2 个、高并发进入 Compute-bound 直接关停为 0）。

为了不把区间二分/遍历带入每步 CPU 热路径，`build_dynamic_sd_schedule_lookup()` 在启动期就把配置展开为长度为 `max_num_seqs + 1` 的稠密数组 `self.dynamic_sd_lookup`（空洞区间自动继承前一段的 `K`，尾部延续最后一段，且始终封顶于 `vllm_num_speculative_tokens`）。每步 `schedule()` 打包前只需一次数组下标访问，把结果写入 `SchedulerOutput.num_spec_tokens_to_schedule`，决定 **Worker 本步执行完后为下一步提议多少个草稿 token**（以及 `AsyncScheduler` 下一步的占位长度）：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L1192–L1197（连续节选）
# Dynamic speculative decoding: compute optimal K
num_spec_tokens_to_schedule = self.num_spec_tokens
if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
    num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
        len(num_scheduled_tokens)
    ]
```

### 3.5 验收结算、拒绝回滚与语法过滤

由于 `_update_after_schedule()` 在前向开始前已经把全部 `1 + num_draft_tokens` 乐观加到了 `request.num_computed_tokens`（以及异步时的 `num_output_placeholders`）上，当 `update_from_output()` 收到模型实际返回的 `generated_token_ids` 时：
- 常规自回归模型（`num_sampled = 1`）至少产出 1 个主采样 token，因此实际接受的草稿数 `num_accepted = max(len(generated_token_ids) - num_sampled, 0)`，被拒绝数 `num_rejected = num_draft_tokens - num_accepted`。
- 若结果非陈旧（`not output_is_stale`），必须把 `num_computed_tokens` 与 `num_output_placeholders` **各自减去 `num_rejected`**，让被拒草稿对应的逻辑位置回滚，下一轮从最后一个被接受/修正的 token 之后重新接续计算。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：update_from_output
# 源码范围：L1766–L1791（连续节选）
scheduled_spec_token_ids = (
    scheduler_output.scheduled_spec_decode_tokens.get(req_id)
)
if scheduled_spec_token_ids and (
    generated_token_ids or self.num_sampled_tokens_per_step == 0
):
    num_draft_tokens = len(scheduled_spec_token_ids)
    num_sampled = self.num_sampled_tokens_per_step
    num_accepted = max(len(generated_token_ids) - num_sampled, 0)
    num_rejected = num_draft_tokens - num_accepted
    # Rejections roll back num_computed_tokens (and, under async
    # scheduling, num_output_placeholders, which covers the spec
    # tokens). A stale rejection count predates the preemption
    # rollback and must not apply.
    if not output_is_stale:
        if request.num_computed_tokens > 0:
            request.num_computed_tokens -= num_rejected
        if request.num_output_placeholders > 0:
            request.num_output_placeholders -= num_rejected
    spec_decoding_stats = self.make_spec_decoding_stats(
        spec_decoding_stats,
        num_draft_tokens=num_draft_tokens,
        num_accepted_tokens=num_accepted,
        num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
        request_id=req_id,
    )
```

随后生成的草稿 token 会经两条入口注入并受 Structured Output 语法校验：
- **同步模式（`update_draft_token_ids`，L2146–L2166）**：直接用 `grammar.validate_tokens(spec_token_ids)` 过滤掉不合规草稿后赋给 `request.spec_token_ids`（Prefill 分块直接清空忽略）。
- **异步/占位替换模式（`update_draft_token_ids_in_output`，L2168–L2203）**：此时 `SchedulerOutput` 已用占位草稿构造完毕，必须**保持槽位长度不变**——先截断至 `orig_num_spec_tokens`，过滤掉违反语法的草稿后，把缺失位置补回 `-1` 哑 token，并将 `num_invalid_tokens` 记入 `scheduler_output.num_invalid_spec_tokens`，以免把语法过滤掉的草稿错误算作模型自身拒绝率。

## 4. 容易误解的点

- **`pad_spec_decode` 不会改变任何数学输出，但会略微拉低统计接受率**：塞进去的 `[-1] * K` 哑草稿只为把该请求的输入宽度凑齐到 `1 + K` 以触发 Full CUDA Graph，在验证阶段必被拒绝，下一轮 `num_computed_tokens` 会精准减去 `K` 回到真实位置。
- **为什么开启 `dynamic_sd_lookup` 时会关闭 `pad_spec_decode`？**：见 L885 `self.dynamic_sd_lookup is None`——在动态 `K` 模式下，不同步次（甚至新老请求交接时）每条请求携带的草稿长度本身就可能不同，不再假定全 batch 固定为 `self.num_spec_tokens`，强行按最大 `K` padding 反而破坏动态缩 `K` 的初衷。
- **被拒绝草稿的 KV 物理块并不需要立刻逐个 `free()`**：`num_computed_tokens` 回退后，原已分配的物理块仍挂在请求的块表里供下一轮新生成的 token 原地覆写，避免高频反复向块池退块再借块；只有未填满的新块被回退时不会被注册进 Prefix Cache。

## 5. 性能视角与自测

- **Full CUDA Graph 对齐收益远大于单条请求的少量哑算力**：对一条刚进 Decode 的请求多算 $K$ 个 `-1` 哑 token 几乎零成本（Memory-bound 下矩阵算力闲置），却保住了整个几十并发 Decode batch 的 Full CUDA Graph 零启动开销，整步延迟收益极高。
- **Dynamic SD 把静态配置升级为 Roofline 自适应调度**：借助启动期预展开的 `dynamic_sd_lookup` 数组，零 CPU 开销即可在低并发吃满延迟红利、高并发自动降 $K$ 归零避开算力反转，同时避免了线上人工反复调参。

**自测思考：**
1. 在 `update_from_output()` 中，如果某条请求本步安排了 `num_draft_tokens = 3` 个草稿，验证后接受了 2 个（即 `generated_token_ids` 长度为 3：2 个接受草稿 + 1 个修正/额外 token），`num_computed_tokens` 应该回退多少？如果 3 个草稿全被接受（返回 4 个 token），回退多少？
2. 在 `WAITING` 路径中，如果当前批次已经混入了一个 Prefill 分块（`prefill_scheduled == True`），为什么 `pad_spec_decode` 条件会自动跳过不再 padding？
3. 在异步投机采样 + 结构化输出场景下，为什么 `update_draft_token_ids_in_output()` 过滤掉不合规草稿后必须补回 `-1` 而不是直接缩短列表长度？

> [!note]- 参考答案
>
> 1. **分别回退 1 和 0**：按源码公式 `num_accepted = len(generated_token_ids) - 1`，`num_rejected = num_draft_tokens - num_accepted`。接受 2 个时 `num_accepted = 3 - 1 = 2`，`num_rejected = 3 - 2 = 1`，回退 1 个被拒草稿的位置；全部 3 个接受时 `num_accepted = 4 - 1 = 3`，`num_rejected = 0`，不回退（多赚的第 4 个 bonus token 追加进 `_all_token_ids` 后，自然成为下一轮待算的新位置）。
>
> 2. **存在 Prefill 分块时本步已不再是 Uniform Decode**：只要批次里混入了长 Prefill chunk，各请求本轮处理的 token 数本来就不相等，本步已经无法走 Uniform Decode 的 Full CUDA Graph 路径；此时再对单 token 新请求做 `pad_spec_decode` 既换不来 CUDA Graph 加速，还白白消耗 `token_budget` 与计算量，因此通过 `not prefill_scheduled` 关闭。
>
> 3. **调度计划的 `num_scheduled_tokens` 与 KV 槽位已在前一步定死**：`update_draft_token_ids_in_output()` 是在 `SchedulerOutput` 已经生成（`num_scheduled_tokens`、`num_computed_tokens`、`num_output_placeholders` 与 KV 块数均按 `orig_num_spec_tokens` 锁定）之后才把真实草稿填入占位槽的；如果直接缩短列表，会造成元数据长度与已分配输入张量/进度计数彻底错位。补入 `-1` 既保住了长度不变量，又能被 Worker 安全拒绝并经 `num_invalid_spec_tokens` 从接受率统计中剔除。

[章节目录](../README.md) · [上一篇：异步调度、输出占位与抢占 Stale Output](02-Async-Scheduling.md) · [关联：03 · 投机采样与 MTP](../../../../03-Kernels-and-Optimization/04-speculative-decoding/README.md)
