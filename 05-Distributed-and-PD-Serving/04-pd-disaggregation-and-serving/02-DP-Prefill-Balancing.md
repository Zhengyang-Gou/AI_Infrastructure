---
module: 05-Distributed-and-PD-Serving
submodule: 04-pd-disaggregation-and-serving
topic: 04-pd-disaggregation-and-serving
done: true
---

# 02 · DP Prefill Balancing：跨 Rank 步调对齐与 Prefill 节流

## 1. 核心问题与设计动机

在 **DP Attention + EP（Expert Parallelism）FFN**（如 DeepSeek-V3/R1 等大规模 MoE 推理部署）中，多个 Data Parallel rank 各自维护独立的请求队列与 `Scheduler`，但在每一层 MoE 的 All-to-All Dispatch/Combine 处必须 **全员 lockstep 同步**——每一步的耗时取决于所有 DP rank 中**最慢的那个 rank**。

这就引发了严重的**跨 Rank 木桶效应（Straggler Problem）**：
- 设想有 8 个 DP rank，各跑着 20 条 Decode 请求（单步约 15ms）；
- 若每个步次总有某 1 个 rank 碰巧收到一条长 Prefill（单步耗时 60ms），其余 7 个在做纯 Decode 的 rank 就必须每步白等 45ms；
- 如果 8 个 rank 错峰各接 1 条长 Prefill，就会连续拖慢 **8 步**（总耗时 $8 \times 60 = 480\text{ms}$）；
- 反过来，如果把各 rank 的 Prefill 刻意攒到**同一个对齐步次**一起放行，只需要付出 **1 步** 60ms，其余 7 步全员高速纯 Decode（总耗时 $60 + 7 \times 15 = 165\text{ms}$）！

vLLM V1 在 `DPEngineCoreProc` 与 `Scheduler.schedule()` 中联手实现了轻量、零额外通信的 **DP Prefill Balancing（Prefill 节流与节拍对齐）** 机制。本篇沿源码拆解这一调度分支；单机基础预算模型见 [03 · Scheduler](../../04-Inference-Engines/vllm-v1/03-Scheduler/README.md)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [core.py](../../repos/vllm/vllm/v1/engine/core.py) | `DPEngineCoreProc._should_throttle_prefills` | 用跨 DP rank 一致的 `step_counter` 判定当前是否为非对齐节流步 |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `Scheduler.schedule(throttle_prefills=...)` | 结合饱和标记与 Decode 存在性计算 `defer_prefills`，跳过/暂停 Prefill |
| [interface.py](../../repos/vllm/vllm/v1/core/sched/interface.py) | `SchedulerInterface.schedule` | 定义 `throttle_prefills` 调度契约 |

| 关键变量 | 含义与作用 |
| --- | --- |
| `step_counter` | 跨所有 DP rank 严格同步的步计数器（新 wave 启动时归零） |
| `prefill_schedule_interval` | 放行 Prefill 的步次间隔 $N$；$N \le 1$ 表示关闭节流 |
| `prefill_capacity_bound` | 调度器记忆上一轮放行步结束后 `self.waiting` 是否仍有积压（饱和自解除开关） |
| `defer_prefills` | 本轮最终是否延迟 Prefill 计算的布尔决策 |

```mermaid
flowchart LR
    A["DP Rank 0..7<br/>共享同频 step_counter"] --> B{"step_counter % interval == 0 ?"}
    B -->|"是：对齐放行步"| C["throttle_prefills = False<br/>正常排 Prefill + Decode"]
    C --> D["更新 prefill_capacity_bound = bool(waiting)"]
    B -->|"否：非对齐节流步"| E{"已饱和 OR 无活跃 Decode ?"}
    E -->|"是：解除节流"| C
    E -->|"否：defer_prefills = True"| F["RUNNING 跳过 is_prefill_chunk<br/>WAITING 仅放行只差 1 token 的请求<br/>全员跑高速纯 Decode"]
```

## 3. 主干机制与关键代码

### 3.1 零通信同频节拍：用 `step_counter` 决定何时触发节流

因为 DP 组内所有 rank 在每一步都 lockstep 前进（空闲 rank 甚至会跑 dummy pass 保持同步），各 rank 本地的 `self.step_counter` 天然完全一致，**无需任何额外 AllReduce 或中心协调 RPC** 就能算出同一套放行节拍：

```python
# 文件：vllm/v1/engine/core.py
# 类：DPEngineCoreProc
# 函数：_should_throttle_prefills
# 源码范围：L2092–L2099（连续节选）
def _should_throttle_prefills(self) -> bool:
    # Throttle new prefills to cadence-aligned steps for DP balancing.
    # step_counter is identical across DP ranks. On a fresh wave the
    # counter is 0, so prefills are admitted immediately after idle.
    return (
        self.prefill_schedule_interval > 1
        and self.step_counter % self.prefill_schedule_interval != 0
    )
```

注意注释里的一个巧思：**全新波次（fresh wave）从空闲唤醒时 `step_counter == 0`**，`0 % interval == 0` 立即放行，不会让冷启动的首批请求无故空等一个间隔。

### 3.2 `defer_prefills` 三重门控：只在“不浪费算力”的前提下延后 Prefill

`Scheduler.schedule(throttle_prefills=...)` 收到节流信号后，并不会盲目一刀切，而是叠加两道自动绕过条件：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L477–L481（连续节选）
# DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
# all prefill compute unless saturated.
defer_prefills = (
    throttle_prefills and not self.prefill_capacity_bound
) and any(not r.is_prefill_chunk for r in self.running)
```

三项条件必须**同时为真**才触发本轮延迟：
1. `throttle_prefills == True`：当前是非对齐步；
2. `not self.prefill_capacity_bound`：本 rank 未处于队列饱和态；
3. `any(not r.is_prefill_chunk for r in self.running)`：本 rank 当前至少有一条处于 Decode 阶段的运行请求——如果本 rank 根本没有 Decode 可跑，延后 Prefill 只会迫使自己空跑 dummy pass，毫无意义，因此直接放行 Prefill。

当 `defer_prefills == True` 时，两条调度路线分别做出精准响应：

- **RUNNING 路径**（L510–L514）：对仍在分块 Prefill 的请求（`request.is_prefill_chunk`）执行 `continue` 暂挂，把本步留给同在 `running` 中的 Decode 请求。
- **WAITING 路径**（L870–L873）：查完本地/远端前缀命中后，若请求还需要超过 1 个 token 的本地计算（`num_computed_tokens < request.num_tokens - 1`），直接 `break` 停止接纳；反之若前缀几乎全命中、只剩最后 1 个 token（等价于一次 Decode 计算量，如 PD 分离刚完成远端 KV 拉取的请求），依然允许立即入队！

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L510–L514（连续节选）
if defer_prefills and request.is_prefill_chunk:
    # DP prefill balancing: defer this in-progress prefill chunk to a
    # cadence-aligned step; decodes still run to fill this step.
    req_index += 1
    continue
```

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L870–L873（连续节选）
elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
    # DP prefill balancing: defer this step's local prefill
    # compute to a cadence-aligned step.
    break
```

### 3.3 饱和自解除（`prefill_capacity_bound`）

在每次非节流（真正放行 Prefill）的步次结束 WAITING 循环后，调度器检查等待队列是否仍有积压并更新饱和标志：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：schedule
# 源码范围：L1103–L1106（连续节选）
# DP prefill balancing: on a step that admitted prefills (release),
# record whether it was capacity-bound.
if not defer_prefills:
    self.prefill_capacity_bound = bool(self.waiting)
```

如果上一轮放行步把整个预算吃光、`self.waiting` 依然非空，说明系统已经处于高负载饱和态（大概率多数 rank 都有 Prefill 要算，不存在稀疏错峰），于是将 `prefill_capacity_bound` 置为 `True`，后续步次自动关闭节流全速消化积压，直到某个放行步彻底排空 `self.waiting` 后再重新恢复节拍对齐。

## 4. 容易误解的点

- **不会阻挡 PD 分离中刚拉完远端 KV 的请求**：由于 WAITING 路径的判断条件是 `num_computed_tokens < request.num_tokens - 1`，而不是一刀切跳过整个 WAITING 循环，因此远端 KV 全命中后退回 1 token（`num_computed_tokens == num_tokens - 1`）的请求在节流步也能照常进入 Decode，避免无谓拉长首 token 延迟。
- **不等于“全局禁止混批”**：对齐放行步（`step_counter % interval == 0`）依然采用统一的 Chunked Prefill 混批，只是把原本随机散落在任意步次的 Prefill 汇聚到对齐步集中消化。
- **TTFT 与 TPOT 的可控权衡**：节流会给中低负载下新到达的 Prefill 增加最多 `interval - 1` 步（通常几十毫秒）的排队等待，但换来整个 DP 组大部分步次的稳定极速 Decode（TPOT 与整群有效吞吐显著提升）。

## 5. 性能视角与自测

- **无需中心协调器的分布式协同**：完全依赖 DP 组天然一致的 `step_counter` 做时间分槽（Time-Slotted Alignment），零网络通信开销即可大幅缓解 MoE EP+DP 下的 Prefill/Decode 错峰尾延迟。
- **与 PD 分离形成互补**：强隔离场景可直接部署 xPyD 物理分离（见 [01 · KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md)）；而在同构部署（Colocated DP+EP）不便拆物理节点时，DP Prefill Balancing 相当于在时间维度上做“软 PD 分离”。

**自测思考：**
1. 为什么 `defer_prefills` 判定中必须加上 `any(not r.is_prefill_chunk for r in self.running)`？如果去掉这一项会发生什么？
2. 为什么 WAITING 路径不是直接跳过整个循环，而是写成 `elif defer_prefills and num_computed_tokens < request.num_tokens - 1: break`？
3. 高并发压测下如果每个 rank 的 `waiting` 队列始终排着长队，开启 `prefill_schedule_interval=4` 会导致吞吐掉成原来的 1/4 吗？为什么？

> [!note]- 参考答案
>
> 1. **防止本 rank 无 Decode 可跑时白白空转**：如果当前 `self.running` 为空或全部都在 Prefill 分块，没有任何 Decode 请求可以填充这一步，那么推迟 Prefill 只会导致本 rank 这一步什么活都不干（跑 dummy pass），纯浪费计算周期，因此此时应当直接解除节流执行 Prefill。
>
> 2. **放行几乎 100% 命中前缀缓存（含远端 KV 命中）的轻量请求**：当 `num_computed_tokens == request.num_tokens - 1` 时，该请求本轮只需算 1 个 token，计算代价与普通 Decode 完全相同，不会制造 Prefill 木桶长尾；放它进场可以立刻开始生成，无需等到下一个对齐步。
>
> 3. **不会**：高并发压测下每次放行步结束后 `self.waiting` 仍非空，`self.prefill_capacity_bound` 会保持为 `True`，从而令 `defer_prefills` 恒为 `False`（自动旁路节流），每一步都满负荷消化 Prefill 与 Decode，只在“中低负载、Prefill 稀疏随机到达”区间才发挥步调对齐作用。

[返回本节目录](README.md) · [上一篇：KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md) · [关联：03 · Scheduler](../../04-Inference-Engines/vllm-v1/03-Scheduler/README.md)
