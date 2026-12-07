---
module: 01-Foundations
submodule: 02-infra-coding
topic: 03-queues-and-schedulers
done: false
---

# 02 · 无锁 SPSC 环形缓冲区

> **这一篇学完要搞懂：** 单生产者单消费者（SPSC）流水线怎么做到完全不加 `mutex`，只用原子头尾指针和 `acquire/release` 跑在纳秒级。

## 1. 先看一个具体问题

调度线程源源不断把构造好的轻量消息交给执行线程（或网卡收发环队列），严格只有 1 个写线程和 1 个读线程。每次入队出队都加锁/解锁太浪费，需要无锁 **SPSC Ring Buffer**。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

数组长度 `cap` 取 **2 的幂**（用位运算 `idx & (cap - 1)` 代替昂贵的取模 `%`），`head_` 和 `tail_` 用**单调递增无符号整数**并按 64B 隔离防伪共享：

```text
buf[0..7] (cap=8, mask=7):
  [ 0 ] [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ] [ 6 ] [ 7 ]
          ▲                 ▲
      head_(消费者改)    tail_(生产者改)
空: head == tail      满: (tail - head) == cap
```

**手推一遍：**
1. 生产者先读自己的 `tail_`（`relaxed`，只有自己改），再 `acquire` 读 `head_` 判满。
2. 确认未满后，把数据写入 `buf[tail & mask]`。
3. 最后用 **`memory_order_release`** 把 `tail_ = tail + 1`——确保数据写入一定在 `tail_` 更新前对消费者可见！

## 3. 容易混的点

- **为什么只适用于 SPSC，不能直接用于 MPMC？** 因为多生产者同时读 `tail_` 并写入同一个槽位会发生覆盖竞争，MPMC 必须用 CAS 争抢槽位并给每个槽位加序列号（Sequence Number）。

## 4. 核心代码实现（C++17）

```cpp
#include <atomic>
#include <vector>

template <typename T>
class SPSCRingBuffer {
    const size_t cap_, mask_;
    std::vector<T> buf_;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};

public:
    explicit SPSCRingBuffer(size_t cap_pow2)
        : cap_(cap_pow2), mask_(cap_pow2 - 1), buf_(cap_pow2) {}

    bool try_push(const T& v) {
        size_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_.load(std::memory_order_acquire) == cap_) return false;
        buf_[t & mask_] = v;
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) {
        size_t h = head_.load(std::memory_order_relaxed);
        if (tail_.load(std::memory_order_acquire) == h) return false;
        out = buf_[h & mask_];
        head_.store(h + 1, std::memory_order_release);
        return true;
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么无符号整数 `tail_` 溢出回绕到 0 后，`t - h == cap_` 依然成立？
- [ ] `try_push` 里为什么读 `tail_` 可以用 `relaxed`，但读 `head_` 必须用 `acquire`、写 `tail_` 必须用 `release`？
