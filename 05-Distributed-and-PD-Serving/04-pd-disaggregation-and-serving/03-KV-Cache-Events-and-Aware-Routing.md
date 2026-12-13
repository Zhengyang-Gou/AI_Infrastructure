---
module: 05-Distributed-and-PD-Serving
submodule: 04-pd-disaggregation-and-serving
topic: 04-pd-disaggregation-and-serving
done: true
---

# 03 · KV Cache Events 与集群感知路由协同

## 1. 核心问题与设计动机

单机引擎内部的 [Prefix Cache](../../04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/04-Prefix-Cache-and-Eviction.md) 可以把长系统提示词和多轮对话的 TTFT 压低一个数量级，但一放进 **多副本 / 多 DP Rank 集群** 里就会立刻失效：如果上层网关只用轮询（Round-Robin）或最小连接数（Least-Connections）分发请求，第 1 轮对话落在节点 A 算出的 KV 缓存，第 2 轮被分到节点 B 就会 100% cache miss，被迫从头重算。

要让集群级 **KV-Aware Router**（如 llm-d、NVIDIA Dynamo、SGLang Router）精准知道“哪张卡 / 哪个 DP Rank 此刻正缓存着哪些前缀块”，又不能在每次路由前同步 RPC 轮询所有推理节点，vLLM V1 在引擎内部构建了异步、单调有序、支持断线重放的 **KV Cache Events 推送通道**：由 `BlockPool` 产生细粒度块生命周期事件，经 `KVCacheManager` 补充语义元数据，最终由 `Scheduler.update_from_output()` 合并外置 `KVConnector` 事件，通过后台线程的 `ZmqEventPublisher` 零阻塞广播给集群路由层。

本篇聚焦 vLLM V1 引擎侧的事件模型、发射时机与发布机制；单机块池与前缀哈希见 [04 · KV Cache Management](../../04-Inference-Engines/vllm-v1/04-KV-Cache-Management/README.md)，PD 分离调度状态机见 [01 · KVConnector 与 PD 分离调度器状态机](01-KVConnector-and-PD-Scheduler-State-Machine.md)。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 方法 | 职责 |
| --- | --- | --- |
| [kv_events.py](../../repos/vllm/vllm/distributed/kv_events.py) | `BlockStored`、`BlockRemoved`、`AllBlocksCleared`、`KVEventBatch`、`ZmqEventPublisher` | 定义 `msgspec` 零 GC 事件结构与带回放缓冲区的后台 ZMQ 发布器 |
| [block_pool.py](../../repos/vllm/vllm/v1/core/block_pool.py) | `cache_full_blocks`、`emit_cached_block_events`、`_emit_block_removed_events`、`reset_prefix_cache`、`take_events` | 在块写入、复用上报、淘汰与重置时向 `kv_event_queue` 追加事件 |
| [kv_cache_manager.py](../../repos/vllm/vllm/v1/core/kv_cache_manager.py) | `get_computed_blocks`、`take_events` | 按 `kv_cache_report_mode="full"` 补报复用事件，并给 `BlockStored` 标注注意力规格元数据 |
| [scheduler.py](../../repos/vllm/vllm/v1/core/sched/scheduler.py) | `update_from_output`（L1995–L2011） | 聚合本地块池与 `KVConnector` 事件并调用 `kv_event_publisher.publish(batch)` |

| 事件类型 | 发射时机 | 核心载荷与路由意义 |
| --- | --- | --- |
| `BlockStored` | 新满块入缓存（`cache_full_blocks`）、部分块登记（`cache_partial_block`），或 `full` 模式下复用命中（`emit_cached_block_events`） | `block_hashes`、`parent_block_hash`、`token_ids`、`block_size`、`lora_name`、`extra_keys`、`medium`、`group_idx` 与规格类型；供路由器构建全局前缀 Radix Tree |
| `BlockRemoved` | 块被新请求覆写淘汰（`_maybe_evict_cached_block`）、外部失效驱逐（`evict_blocks`）或部分块晋升覆写 | `block_hashes`、`medium`、`group_idx`；供路由器从对应节点索引中摘除失效前缀 |
| `AllBlocksCleared` | `reset_prefix_cache()` 成功清空全部前缀缓存 | 无额外载荷；通知路由器瞬间清空该节点/DP Rank 的整棵前缀树 |

```mermaid
flowchart LR
    BP["BlockPool<br/>cache_full_blocks → BlockStored<br/>_maybe_evict → BlockRemoved<br/>reset_prefix_cache → AllBlocksCleared"] -->|"take_events()"| KCM["KVCacheManager<br/>标注 kv_cache_spec_kind<br/>与 sliding_window"]
    CONN["KVConnector<br/>(可选远端/Offload 介质)"] -->|"take_events()"| SCHED["Scheduler.update_from_output()<br/>汇总封装 KVEventBatch"]
    KCM --> SCHED
    SCHED -->|"publish(batch)<br/>入内存 Queue"| PUB["ZmqEventPublisher<br/>独立后台线程 + 自动标注 dp_rank"]
    PUB -->|"PUB Socket (实时推流)"| ROUTER["集群 KV-Aware Router<br/>(llm-d / Dynamo / Gateway)"]
    ROUTER -.->|"ROUTER Socket (丢包/重启按 seq 拉取)"| PUB
```

## 3. 主干机制与关键代码

### 3.1 `BlockPool` 只发射结构事件，`KVCacheManager` 在取出时补充语义规格

为了保持分层解耦，`BlockPool` 并不持有各分组的 `KVCacheSpec`（Full Attention 还是 Sliding Window），它只负责在块状态变更时将 `BlockStored` / `BlockRemoved` / `AllBlocksCleared` 压入 `self.kv_event_queue`，并在 `take_events()` 中以**列表引用替换**（L828–L829）实现零拷贝原子清空。

紧接着，`KVCacheManager.take_events()` 为每条 `BlockStored` 补全 `kv_cache_spec_kind` 与 `kv_cache_spec_sliding_window`，让下游路由消费者能区分混合模型里的不同分组：

```python
# 文件：vllm/v1/core/block_pool.py
# 类：BlockPool
# 函数：take_events
# 源码范围：L820–L830（连续节选）
def take_events(self) -> list[KVCacheEvent]:
    """Atomically takes all events and clears the queue.

    Returns:
        A list of KV cache events.
    """
    if not self.enable_kv_cache_events:
        return []
    events = self.kv_event_queue
    self.kv_event_queue = []
    return events
```

```python
# 文件：vllm/v1/core/kv_cache_manager.py
# 类：KVCacheManager
# 函数：take_events
# 源码范围：L677–L701（连续节选）
def take_events(self) -> list[KVCacheEvent]:
    """Take the KV cache events from the block pool.

    Returns:
        A list of KV cache events.
    """
    events = self.block_pool.take_events()
    for event in events:
        if not isinstance(event, BlockStored):
            continue
        if event.group_idx is None:
            continue
        if event.group_idx < 0 or event.group_idx >= len(
            self.kv_cache_event_metadata
        ):
            logger.warning(
                "Group index `%s` not in KV cache metadata", event.group_idx
            )
            continue
        # Annotate here so BlockPool can keep emitting structural cache
        # events without owning semantic KV cache spec metadata.
        kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
        event.kv_cache_spec_kind = kind
        event.kv_cache_spec_sliding_window = sliding_window
    return events
```

默认情况下，只有**新写入**的完整块才发 `BlockStored`（`incremental` 模式）；如果请求配置了 `kv_cache_report_mode="full"`（`kv_cache_manager.py` L269–L284），在 `get_computed_blocks()` 命中已有缓存时也会调用 `emit_cached_block_events()` 补发一次 `BlockStored`，帮助后接入或无状态的外部网关感知热点复用前缀。

### 3.2 `Scheduler.update_from_output()` 统一汇流并发布，不阻塞主调度循环

每一步执行结算完毕，`Scheduler.update_from_output()` 会把本地 `kv_cache_manager` 的 GPU 缓存事件与可选 `self.connector`（如外置 CPU/SSD/分布式介质）的缓存事件合并为单个 `KVEventBatch(ts=time.time(), events=events)`，再交给 `self.kv_event_publisher.publish(batch)`：

```python
# 文件：vllm/v1/core/sched/scheduler.py
# 类：Scheduler
# 函数：update_from_output
# 源码范围：L1995–L2010（连续节选）
# collect KV cache events from KV cache manager
events = self.kv_cache_manager.take_events()

# collect KV cache events from connector
if self.connector is not None:
    connector_events = self.connector.take_events()
    if connector_events:
        if events is None:
            events = list(connector_events)
        else:
            events.extend(connector_events)

# publish collected KV cache events
if events:
    batch = KVEventBatch(ts=time.time(), events=events)
    self.kv_event_publisher.publish(batch)
```

### 3.3 `ZmqEventPublisher`：后台线程 + DP 自动归属 + `PUB/ROUTER` 断线重放

未启用事件时，工厂返回零开销的 `NullEventPublisher`。启用后，`ZmqEventPublisher` 围绕三个关键生产约束设计（`kv_events.py` L290–L378）：

1. **热路径零网络阻塞**：`publish()` 在主线程里只把 `EventBatch` 塞进内存 `Queue`（`self._event_queue.put(events)`），序列化（`msgspec` 且声明 `gc=False`）与 ZMQ 发送全部卸载到独立后台线程 `_publisher_thread`。
2. **多 DP Rank 隔离与归属**：每个 DP Rank 拥有独立的 `ZmqEventPublisher`，自动按 `data_parallel_rank` 偏移端口（`offset_endpoint_port`）并在 `publish()` 时自动填入 `events.data_parallel_rank`，让 `Scheduler` 自身保持 DP 拓扑无关。
3. **带序号的 `ROUTER` 历史回放（Replay Buffer）**：纯 ZMQ `PUB/SUB` 存在慢连接、瞬断或订阅者晚启动丢包问题；`ZmqEventPublisher` 给每个 batch 赋予严格单调递增序号 `seq` 并把最近 `buffer_steps`（默认 10,000 步）序列化载荷缓存在环形 `deque` 中。一旦路由器发现收到的 `seq` 跳号，可直接向 `replay_endpoint`（ZMQ `ROUTER`）发送缺失的起始 `seq` 拉取补齐，保证全局前缀树状态最终一致。

```python
# 文件：vllm/distributed/kv_events.py
# 类：ZmqEventPublisher
# 函数：publish
# 源码范围：L372–L377（连续节选）
def publish(self, events: EventBatch) -> None:
    if not self._running:
        raise RuntimeError("Publisher is closed")
    if events.data_parallel_rank is None:
        events.data_parallel_rank = self._data_parallel_rank
    self._event_queue.put(events)
```

## 4. 容易误解的点

- **事件发射发生在 `schedule()` 的 `allocate_slots()` 期间，但对外广播发生在 `update_from_output()`**：`BlockPool` 在分配并登记满块哈希时就把 `BlockStored` 放进了队列，但直到本步 GPU 执行返回进入 `update_from_output()` 才真正 `take_events()` 并 `publish()`，防止路由层过早把尚未算完的块当成已就绪前缀。
- **单机 `BlockRemoved` 并不是在请求 `free()` 瞬间发出的**：如 [04 · 前缀缓存与淘汰](../../04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/04-Prefix-Cache-and-Eviction.md) 所述，请求释放仅让 `ref_cnt` 归零，块仍留在 GPU 空闲队列里可被前缀命中；只有当块真正被后续分配覆写淘汰（`_maybe_evict_cached_block()`）或被外部失效驱逐（`evict_blocks()`）时，才发射 `BlockRemoved`。
- **外部路由器必须能复现完全一致的链式哈希**：`BlockStored` 除了给出 `block_hashes` 与 `parent_block_hash`，还附带 `token_ids`、`lora_name` 和逐块 `extra_keys`（含多模态标识与 `cache_salt`），使路由层即便采用不同语言（如 Rust/Go）也能严格对齐每个块的哈希键。

## 5. 性能视角与自测

- **`msgspec.Struct(array_like=True, gc=False)` 压低 CPU 与 GC 抖动**：高并发下每步可能产生数十条块事件；用 C 扩展实现的 `msgspec` 结构体且关闭 Python 循环 GC 追踪，把序列化耗时与对象管理开销压到微秒级。
- **事件驱动（Push）完胜轮询（Pull）**：传统集群通过定时扫描或请求前探针查询各节点缓存状态，既带来高扇出 RPC 延迟又存在陈旧窗口；基于 `PUB/ROUTER` 的增量事件流让路由器在本地内存中实时维护全局前缀索引，单次路由决策只需微秒级本地树查找，同时还能结合各节点实时负载做“缓存命中收益 vs 排队延迟”的联合打分。

**自测思考：**
1. 为什么 `BlockRemoved` 事件是在 `_maybe_evict_cached_block()`（块被新分配覆写时）发射，而不是在请求结束调用 `free_blocks()` 时发射？
2. 为什么 `ZmqEventPublisher` 除了 `PUB` 套接字之外，还要额外维护一个 `buffer_steps` 环形队列与 `ROUTER` replay 端点？
3. 在同一节点运行 8 个 DP Rank 时，集群路由器怎么区分同一段 System Prompt 的 `BlockStored` 事件到底来自哪一个 DP Rank？

> [!note]- 参考答案
>
> 1. **因为请求 `free_blocks()` 后该块仍在 GPU 里可被前缀缓存命中**：`free_blocks()` 只是把 `ref_cnt` 减为 0 并把带哈希的块挂到空闲队列尾部，数据并未消失，新请求路由到该节点依然可以零拷贝“复活”复用。只有在块池压力导致该块被 `get_new_blocks()` 借走覆写并触发 `_maybe_evict_cached_block()` 时，它的前缀数据才真正失效，此时发射 `BlockRemoved` 才与节点真实缓存状态一致。
>
> 2. **弥补 ZMQ `PUB/SUB` 不可靠传输导致的全局前缀树状态漂移**：纯 `PUB/SUB` 在网络闪断、缓冲区溢出或路由器晚于引擎启动时会静默丢消息——哪怕只漏掉一条 `BlockRemoved` 或 `AllBlocksCleared`，路由器的前缀索引就会长期保留幽灵缓存并不断把请求导错节点。给批次编单调 `seq` 并配 `ROUTER` 回放缓冲区后，订阅者一旦检测到序号不连续，即可按缺失序号精准补拉历史事件恢复一致。
>
> 3. **每个 DP Rank 拥有独立的 `ZmqEventPublisher`，自动偏移端口并打上 `data_parallel_rank` 标签**：创建 `Scheduler` 时把 `parallel_config.data_parallel_index` 传给 `EventPublisherFactory.create()`，`ZmqEventPublisher` 会自动按 rank 偏移监听端口，并在每次 `publish()` 时把 `events.data_parallel_rank` 填入 `EventBatch`，因此路由器可以精确把前缀块索引到 `(node, dp_rank)` 粒度。

[返回本节目录](README.md) · [上一篇：DP Prefill Balancing](02-DP-Prefill-Balancing.md) · [关联：04 · 前缀缓存与淘汰](../../04-Inference-Engines/vllm-v1/04-KV-Cache-Management/Core-Modules/04-Prefix-Cache-and-Eviction.md)
