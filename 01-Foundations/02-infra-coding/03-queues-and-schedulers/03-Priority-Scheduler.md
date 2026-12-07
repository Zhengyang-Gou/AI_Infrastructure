---
module: 01-Foundations
submodule: 02-infra-coding
topic: 03-queues-and-schedulers
done: false
---

# 03 · 防饥饿优先级调度器

> **这一篇学完要搞懂：** 怎么用堆实现带优先级与到达时间打破平局的调度器，以及怎么防止高优请求源源不断把低优请求彻底饿死。

## 1. 先看一个具体问题

推理集群同时承接在线交互请求（高优先级，要求低 TTFT）和离线批量任务（低优先级）。如果严格按静态优先级调度，只要在线流量一直没停，低优离线请求会永远卡在等待队列里超时（饥饿 Starvation）。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

用大顶堆维护等待请求，并通过 **Aging（老化提权）** 或 **虚拟截止时间（Virtual Deadline）** 避免饥饿：

```text
虚拟截止时间公式（无需每轮遍历重排整个堆！）：
  vdeadline = arrival_time + base_slack / weight
  -> 权重越高的请求 vdeadline 越小（越早被最小堆弹出）
  -> 低优请求 arrival_time 早，随着时间推移 vdeadline 自然小于新来的高优请求！
```

**手推一遍（`base_slack = 100ms`）：**
1. `t = 0ms`：低优请求 L（`weight = 1`）到达 → `vdeadline = 0 + 100 = 100`。
2. `t = 20ms`：高优请求 H1（`weight = 5`）到达 → `vdeadline = 20 + 20 = 40` → `40 < 100`，H1 优先插队！
3. `t = 90ms`：又来高优请求 H2（`weight = 5`）→ `vdeadline = 90 + 20 = 110` → `100 < 110`，**老请求 L 自然反超 H2 得到调度，绝不饿死！**

## 3. 两种防饥饿方案对比

| 方案 | 堆维护复杂度 | 优缺点 |
| :--- | :--- | :--- |
| **定时遍历加分 Aging** | 每次提权需 O(N) 重建堆 | 直观，但队列大时开销高 |
| **虚拟截止时间（EDF / WFQ 思想）** | **始终 O(log N)，无需改堆中旧元素** | 工程最优雅，天然防饥饿 |

## 4. 核心代码实现（C++17 最小堆虚拟截止时间调度器）

```cpp
#include <cstdint>
#include <queue>
#include <vector>

struct Task {
    int id;
    double vdeadline; // 越小越优先
    uint64_t seq;     // 相同 vdeadline 时按先来先服务打破平局
};

struct TaskCmp {
    bool operator()(const Task& a, const Task& b) const {
        if (a.vdeadline != b.vdeadline) return a.vdeadline > b.vdeadline; // 最小堆
        return a.seq > b.seq;
    }
};

class FairPriorityScheduler {
    std::priority_queue<Task, std::vector<Task>, TaskCmp> pq_;
    uint64_t next_seq_ = 0;

public:
    void submit(int id, double now_ms, double weight, double base_slack_ms = 100.0) {
        double vdl = now_ms + base_slack_ms / weight;
        pq_.push(Task{id, vdl, next_seq_++});
    }

    bool pop(Task& out) {
        if (pq_.empty()) return false;
        out = pq_.top();
        pq_.pop();
        return true;
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么 C++ `std::priority_queue` 默认是大顶堆，要做成按 `vdeadline` 从小到大弹出的最小堆，Comparator 应该写 `>` 还是 `<`？
- [ ] 虚拟截止时间公式为什么能做到**不修改堆里已有元素**却自动实现防饥饿老化？
