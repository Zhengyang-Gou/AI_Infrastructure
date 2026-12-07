---
module: 01-Foundations
submodule: 02-infra-coding
topic: 04-rate-limiting
done: false
---

# 01 · 令牌桶限流（Token Bucket）

> **这一篇学完要搞懂：** 不用后台定时线程，怎么在 O(1) 内用「惰性补充」实现支持突发流量和按 token 权重扣减的线程安全令牌桶。

## 1. 先看一个具体问题

大模型 API 网关要限制某租户的 **TPM（Tokens Per Minute）**：既要限制长期平均速率，又要允许偶尔瞬间发一条较长的 Prompt（受控突发 Burst）。固定时间窗口会在窗口边界出现双倍瞬时峰值，令牌桶能干净解决。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

```text
以 rate/s 速率惰性补充 ──▶ [ 令牌桶 (容量 capacity) ] ──▶ 扣 cost 个令牌（够则放行）
```

**手推一遍（`rate = 10/s`, `capacity = 20`, 初始 `tokens = 20`）：**
1. `t = 0.0s`：突发请求需要 `cost = 15` → `20 >= 15` 放行，剩 `5`。
2. `t = 0.5s`：请求需要 `cost = 12` → 惰性补 `0.5 * 10 = 5`，当前 `min(20, 5 + 5) = 10 < 12` → 拒绝。
3. `t = 1.0s`：再补 `0.5 * 10 = 5` → `15 >= 12` 放行，剩 `3`。

## 3. 关键工程细节

- **时钟选择**：必须用 **`std::chrono::steady_clock`**（单调递增），绝不用 `system_clock`（NTP 校时回拨会导致 `elapsed < 0` 限流失灵）。
- **大请求超容**：若单条 Prompt `cost > capacity`，可选择直接拒收，或允许“预支欠债”（`tokens_` 变负，后续请求等它还清归零后再放行）。

## 4. 核心代码实现（C++17 线程安全）

```cpp
#include <algorithm>
#include <chrono>
#include <mutex>

class TokenBucket {
    using Clock = std::chrono::steady_clock;
    double rate_, capacity_, tokens_;
    Clock::time_point last_;
    std::mutex mu_;

public:
    TokenBucket(double rate, double capacity)
        : rate_(rate), capacity_(capacity), tokens_(capacity), last_(Clock::now()) {}

    bool allow(double cost = 1.0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto now = Clock::now();
        double elapsed = std::chrono::duration<double>(now - last_).count();
        tokens_ = std::min(capacity_, tokens_ + elapsed * rate_);
        last_ = now;
        if (tokens_ >= cost) {
            tokens_ -= cost;
            return true;
        }
        return false;
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么不用后台线程每秒往桶里加令牌，而是在每次 `allow()` 时现算？
- [ ] 如果使用 `system_clock`，系统时间被 NTP 往回调 5 秒会发生什么？
