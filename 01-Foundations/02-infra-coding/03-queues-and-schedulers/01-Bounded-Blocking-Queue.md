---
module: 01-Foundations
submodule: 02-infra-coding
topic: 03-queues-and-schedulers
done: false
---

# 01 · MPMC 有界阻塞队列

> **这一篇学完要搞懂：** 怎么用一把 `mutex` + 两个 `condition_variable` 写出支持多生产者/多消费者反压和优雅退出的阻塞队列。

## 1. 先看一个具体问题

多个请求线程往队列里塞任务，消费速度跟不上时如果队列无界，内存会直接打爆 OOM；而服务停机时，如果没处理好阻塞中的线程，程序会永久 hang 住退不出去。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

```text
生产者 ──▶ 等 not_full_(size < cap || closed) ──▶ push ──▶ 解锁 ──▶ notify_one(not_empty_)
消费者 ◀── 等 not_empty_(!empty || closed)    ◀── pop  ◀── 解锁 ◀── notify_one(not_full_)
```

**手推边界（`cap = 2`）：**
1. 队列已有 2 个元素，第 3 个生产者调用 `push` → 在 `not_full_` 挂起（实现反压）。
2. 消费者 `pop` 取走 1 个元素，先解锁再 `not_full_.notify_one()` → 唤醒该生产者。
3. 停机调用 `close()` → 持锁置 `closed_ = true`，并对**两个 `cv` 都调 `notify_all()`**，生产者立刻返回 `false`，消费者把队列残余元素排干后返回 `false`。

## 3. 容易混的点

- **为什么用双 `cv` 而不是单 `cv`？** 单 `cv` 下生产者 `notify_one` 可能误唤醒另一个生产者导致死等，被迫改用 `notify_all` 引起“惊群效应”；双 `cv` 精准唤醒。

## 4. 核心代码实现（C++17）

```cpp
#include <condition_variable>
#include <mutex>
#include <queue>

template <typename T>
class BoundedQueue {
    size_t cap_;
    std::queue<T> q_;
    std::mutex mu_;
    std::condition_variable not_empty_, not_full_;
    bool closed_ = false;

public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lk(mu_);
        not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });
        if (closed_) return false;
        q_.push(std::move(item));
        lk.unlock();
        not_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lk(mu_);
        not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return false; // closed 且已排空
        out = std::move(q_.front());
        q_.pop();
        lk.unlock();
        not_full_.notify_one();
        return true;
    }

    void close() {
        { std::lock_guard<std::mutex> lk(mu_); closed_ = true; }
        not_empty_.notify_all();
        not_full_.notify_all();
    }
};
```

## 5. 合上笔记自测

- [ ] `close()` 之后，队列里如果还有 3 个没来得及消费的元素，上面的 `pop()` 是直接丢弃还是先排空再返回 `false`？
- [ ] 为什么要在 `notify_one()` 之前手动调 `lk.unlock()`？
