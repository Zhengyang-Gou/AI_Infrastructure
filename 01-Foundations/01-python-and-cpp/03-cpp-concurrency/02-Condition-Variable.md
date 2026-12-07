---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 03-cpp-concurrency
done: false
---

# 02 · 条件变量与虚假唤醒

> **这一篇学完要搞懂：** 线程怎么不占 CPU 地等待某个条件成立、为什么 `cv.wait` 必须配 `while`/谓词，以及服务关闭时怎么安全唤醒等待线程。

## 1. 先看一个具体问题

消费者线程想等队列非空再取请求：
- 如果循环里不断加锁看 `q.empty()`（忙等）：CPU 100% 空转还抢占生产者的锁；
- 如果用 `condition_variable` 但写成 `if (q.empty()) cv.wait(lk);`：操作系统允许偶发**虚假唤醒（Spurious Wakeup）**，或者醒来重新抢锁前队列刚被别的消费者抢空，直接访问 `q.front()` 崩溃！

## 2. 它是怎么工作的？

```text
消费者拿 unique_lock ──▶ 检查谓词 (!q.empty() || stopped)
                             │
                条件不满足 ◀──┴──▶ 条件满足：取数据并解锁
                     │
                     ▼
          cv.wait 原子完成两步：
          1. 释放 mutex 并挂起线程（0 CPU 占用）
          2. 收到 notify 后重新抢锁，再次循环验证谓词
```

两条必记工程细节：
1. **永远用谓词重载** `cv.wait(lk, [&]{ return !q.empty() || stopped; });`（等价于 `while`）。
2. **先解锁再通知**：生产者改完数据先 `lk.unlock()` 再 `cv.notify_one()`，避免消费者醒来瞬间撞在还没释放的锁上二次休眠。

## 3. 容易混的概念对比

| 做法 | CPU 占用 | 安全性 | 说明 |
| :--- | :--- | :--- | :--- |
| **`while (q.empty())`** | 100% 空转 | ❌ 持锁死等会死锁 | 绝不能在普通线程用 |
| **`if (q.empty()) cv.wait(lk)`** | 0% | ❌ 怕虚假唤醒与多消费者竞争 | 面试常见错误写法 |
| **`cv.wait(lk, predicate)`** | 0% | ✅ 标准安全写法 | 记得把 `stopped` 写进谓词支持优雅退出 |

## 4. 最小代码：等待 + 优雅退出

```cpp
#include <condition_variable>
#include <mutex>
#include <queue>

std::mutex mu;
std::condition_variable cv;
std::queue<int> q;
bool stopped = false;

bool pop_item(int& out) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [] { return !q.empty() || stopped; }); // 防虚假唤醒 + 可退出
    if (q.empty()) return false;
    out = q.front();
    q.pop();
    return true;
}

void shutdown() {
    { std::lock_guard<std::mutex> lk(mu); stopped = true; }
    cv.notify_all(); // 必须 notify_all 唤醒所有卡在 wait 的线程
}
```

## 5. 合上笔记自测

- [ ] `cv.wait` 内部为什么必须接收 `unique_lock` 而不是 `lock_guard`？
- [ ] 什么是虚假唤醒？为什么 `stopped` 退出标志的修改也必须在持锁的情况下进行？
