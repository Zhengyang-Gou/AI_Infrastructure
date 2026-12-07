---
module: 01-Foundations
submodule: 02-infra-coding
topic: 04-rate-limiting
done: false
---

# 02 · 漏桶限流（Leaky Bucket）

> **这一篇学完要搞懂：** 漏桶如何把任意突发输入强行整形为绝对恒定速率输出，以及它为什么常用于网络发包 Pacing 与防交换机微突发拥塞。

## 1. 先看一个具体问题

RoCEv2 / 智算网络发送端如果瞬间把一整个 KV 块的几百个数据包同时砸进交换机，极易在微秒级把交换机端口缓冲打满并触发 PFC 暂停帧。我们需要下游看到的是**绝对匀速、没有突发的平滑流量**——这就是漏桶（Pacing）的作用。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

```text
任意突发输入 ──▶ [ 固定容量桶 (水位 water <= capacity) ] ──▶ 底部以恒定 rate 匀速流出
                   └─ 桶满溢出：直接丢弃 / 拒绝
```

同样不需要后台定时器，只需记录上次更新时的**剩余水量 `water_`** 和时间戳 `last_`：

**手推一遍（`rate = 10/s`, `capacity = 20`, 初始 `water = 0`）：**
1. `t = 0.0s`：涌入 15 单位流量 → 先漏 `0`，加水后 `water = 15 <= 20` 接收（按 10/s 匀速发走，需 1.5s 发完）。
2. `t = 0.5s`：又涌入 12 单位 → 先漏 `0.5 * 10 = 5`，剩 `water = 10`；若再加 `12` 得 `22 > 20` → **溢出拒绝**！
3. `t = 1.0s`：再漏 `5`，剩 `water = 5`；加 `12` 得 `17 <= 20` → 接收。

## 3. 令牌桶 vs 漏桶对比

| 维度 | 令牌桶（Token Bucket） | 漏桶（Leaky Bucket） |
| :--- | :--- | :--- |
| **输出平滑度** | 允许瞬间放出 `capacity` 大小的突发 | **强制绝对匀速流出（无突发）** |
| **典型场景** | LLM API 网关（允许短时突发、保护平均配额） | 网络发包整形（Pacing）、防止下游队列微突发 |

## 4. 核心代码实现（C++17 O(1) 水位法）

```cpp
#include <algorithm>
#include <chrono>
#include <mutex>

class LeakyBucket {
    using Clock = std::chrono::steady_clock;
    double rate_, capacity_, water_ = 0.0;
    Clock::time_point last_;
    std::mutex mu_;

public:
    LeakyBucket(double rate, double capacity)
        : rate_(rate), capacity_(capacity), last_(Clock::now()) {}

    bool allow(double amount = 1.0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto now = Clock::now();
        double elapsed = std::chrono::duration<double>(now - last_).count();
        water_ = std::max(0.0, water_ - elapsed * rate_);
        last_ = now;
        if (water_ + amount <= capacity_) {
            water_ += amount;
            return true;
        }
        return false;
    }
};
```

## 5. 合上笔记自测

- [ ] 同样是 `rate = 10/s, capacity = 20`，当桶处于初始空闲状态、突然同时来了 15 个请求时，令牌桶和漏桶在**下游看到的发送速率**上有什么本质区别？
- [ ] 在 RDMA / RoCEv2 网络拥塞控制中，发端限速器（Rate Limiter / Pacer）更接近漏桶还是令牌桶？为什么？
