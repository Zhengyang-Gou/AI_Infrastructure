---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 03-Scheduler
done: true
---

# 01 · Request 与调度队列

## 1. 核心问题与设计动机

一条请求在推理引擎中往往跨越几十到上千轮 `step()`：调度时要按到达或优先级顺序扫描队列，模型返回和客户端取消时又要按 `request_id` 瞬间定位对象，被抢占时还得能无损找回完整的 Prompt 与已生成历史以便重算或查前缀缓存。如果只用列表存请求，按 ID 回查会退化为 $O(N)$ 线性扫描；如果把输入和输出拆成两段拼接，每次算前缀哈希或恢复重算都会产生大量拷贝。

`Request` 与 `Scheduler` 的“请求表 + 多队列双索引”正是为上述访问模式而设计。本篇以核心已构造的 `Request` 为输入，止于完成调度器登记与队列归属；消息接收与转换归第 02 章，预算与接纳算法归第 02–04 篇。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [request.py](../../../../repos/vllm/vllm/v1/request.py) | `Request`、`RequestStatus`、`append_output_token_ids` | 维护 token 历史、进度计数、生命周期与前缀块哈希 |
| [scheduler.py](../../../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `Scheduler.__init__`、`add_request`、`_enqueue_waiting_request` | 管理请求总表、等待/运行队列与新请求登记 |
| [request_queue.py](../../../../repos/vllm/vllm/v1/core/sched/request_queue.py) | `FCFSRequestQueue`、`PriorityRequestQueue` | 封装策略队列抽象（详见 Core 03） |

| 核心状态 / 容器 | 职责 |
| --- | --- |
| `self.requests: dict[str, Request]` | 内部 ID → `Request` 主索引，服务结果回写与外部取消的 $O(1)$ 查找 |
| `self.waiting` / `self.skipped_waiting` | 分别存放普通等待（含 `PREEMPTED`）与等待额外依赖的阻塞请求 |
| `self.running: list[Request]` | 已接纳并持有运行槽位的请求列表 |
| `Request._all_token_ids` / `_output_token_ids` | 连续维护完整序列与纯输出序列，对外暴露 `ConstantList` 只读视图 |
| `Request.num_computed_tokens` / `status` | 调度侧计算进度起点（初始为 `0`）与生命周期状态（初始多为 `WAITING`） |

## 3. 主干机制与关键代码

### 3.1 Request 初始化即合并完整 token 历史，并用统一写入入口联动前缀哈希

新请求默认以 `RequestStatus.WAITING` 启动（带结构化输出约束时为 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`），构造时即把 `prompt_token_ids` 拷贝为 `_all_token_ids` 起点，并用 `ConstantList` 包装只读属性 `all_token_ids` 与 `output_token_ids`，禁止外部绕过封装直接修改。后续每产出新 token，必须经 `append_output_token_ids()` 同步写入两份列表并增量触发 `update_block_hashes()`。

```python
# 文件：vllm/v1/request.py
# 类：Request
# 函数：__init__
# 源码范围：L140–L148（连续节选）
self.num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
    prompt_token_ids, prompt_embeds
)
self._output_token_ids: list[int] = []
self._all_token_ids: list[int] = (
    self.prompt_token_ids.copy()
    if self.prompt_token_ids is not None
    else [0] * self.num_prompt_tokens
)
```

```python
# 文件：vllm/v1/request.py
# 类：Request
# 函数：append_output_token_ids
# 源码范围：L249–L260（连续节选）
def append_output_token_ids(
    self,
    token_ids: int | list[int],
) -> None:
    if isinstance(token_ids, int):
        self._output_token_ids.append(token_ids)
        self._all_token_ids.append(token_ids)
    else:
        self._output_token_ids.extend(token_ids)
        self._all_token_ids.extend(token_ids)

    self.update_block_hashes()
```

### 3.2 Scheduler.add_request 将同一对象同时挂载到等待队列与 requests 字典

对于普通非流式新请求，`add_request()` 先调用 `_enqueue_waiting_request()` 按阻塞状态分流到 `skipped_waiting` 或 `waiting`，再写入 `self.requests[request.request_id] = request`，随后通知可选的 KV connector 并记录 `QUEUED` 统计事件。两处容器共享同一个 `Request` 对象引用。

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：add_request
# 源码范围：L2228–L2235（连续节选）
if request.resumable:
    request.streaming_queue = deque()
self._enqueue_waiting_request(request)
self.requests[request.request_id] = request
if self.connector is not None:
    self.connector.on_new_request(request)
if self.log_stats:
    request.record_event(EngineCoreEventType.QUEUED)
```

## 4. 容易误解的点

- **`RUNNING` 不等同于处于 Decode 阶段**：生命周期状态（`WAITING` / `RUNNING` / `PREEMPTED` / `FINISHED_*`）与计算阶段（Prefill / Decode）是两个正交维度；启用 Chunked Prefill 后，刚接纳进 `running` 的长 Prompt 可能还要连续经历多轮 Prefill 分块。
- **`RequestStatus.is_finished()` 通过枚举值序判断**：源码定义任何大于 `PREEMPTED` 的枚举均为结束态（`request.py` L370–L371），因此 `PREEMPTED` 虽退回等待队列，本质仍是未完成请求。
- **`_block_hasher` 刻意不绑定 `self`**：源码以 `Callable[[Request], list[BlockHash]]` 保存未绑定函数并显式传 `self`（`request.py` L205–L208），专门避免产生 `Request → partial → Request` 循环引用而阻碍 Python 引用计数即时回收。

## 5. 性能视角与自测

- **`requests` 字典 + 队列双索引兼顾 $O(1)$ 回查与有序调度**：在单步并发达上千请求时，`update_from_output()` 消费模型输出与 `finish_requests()` 处理外部取消均需按 `request_id` 密集回查；若只有列表将退化为 $O(N^2)$。双索引让队列专注维护调度顺序，字典承接全部 $O(1)$ 随机访问，零对象重复拷贝。
- **`_all_token_ids` 预存完整历史消除抢占恢复与前缀哈希的拼接开销**：连续维护 Prompt + Output 的完整 token 列表，使得每次凑满新块时 `update_block_hashes()` 可直接按切片增量算哈希，且被抢占后能直接拿 `_all_token_ids` 做前缀复用与重算 Prefill，省去反复合并 `prompt + output` 的内存分配。
- **阻塞态独立分流至 `skipped_waiting` 降低常规路径扫描损耗**：将语法编译中、远端 KV 传输中或流式挂起的请求在入队期即剥离出 `waiting`，避免正常待调度请求被阻塞项反复拖累。

**自测思考：**
1. 如果去掉 `self.requests` 字典、只在 `running`/`waiting` 里按 ID 查找请求，哪两个高频核心方法会首当其冲成为 CPU 瓶颈？
2. 为什么 `Request` 要同时维护 `_all_token_ids` 和 `_output_token_ids`，并用 `ConstantList` 防止外部直接 `.append()`？
3. 为什么 `Request._block_hasher` 宁愿在调用时多传一个 `self` 参数，也不使用 `functools.partial(hasher, self)`？

> [!note]- 参考答案
>
> 1. **`update_from_output()` 与 `finish_requests()`**：每步模型返回时，`update_from_output()` 需按 `num_scheduled_tokens` 中的每个 `req_id`（高并发可达上千条）回查对应 `Request`；客户端批量断连或停止串反馈时，`finish_requests()` 同样按 ID 查找目标请求。没有 $O(1)$ 哈希表，这两处高频路径都会退化成 $O(N^2)$ 线性扫描。
>
> 2. **兼顾连续切片读取与只读不变量**：`_all_token_ids` 预存 `Prompt + Output` 完整历史，供增量前缀哈希与抢占重算直接切片，避免反复拼接；`_output_token_ids` 方便直接判断 `num_output_tokens` 与取最后生成 token。对外暴露 `ConstantList` 只读视图，强制所有写入走 `append_output_token_ids()`，保证两份列表长度与 `block_hashes` 永远同步更新。
>
> 3. **防止循环引用阻碍引用计数即时回收**：若用 `functools.partial(hasher, self)`，会产生 `Request → _block_hasher(partial) → Request` 的强引用环，导致请求结束从 `self.requests` 删除后无法通过 Python 引用计数立即释放，只能拖到耗时的循环垃圾回收（GC）才清理，增加内存滞留与 GC 抖动。

[章节目录](../README.md) · [本章概览](../Overview.md) · [下一篇：Token 进度与 RUNNING 请求预算](02-Token-Budget-and-Running-Schedule.md)
