---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 03-cpp-concurrency
done: false
---

# 03 · 原子操作、CAS 与 ABA 问题

> **这一篇学完要搞懂：** 为什么普通 `count++` 会丢数据、`std::atomic` 和 CAS 怎么在用户态不加锁完成更新，以及无锁编程经典大坑 **ABA 问题** 怎么发生的、怎么解。

## 1. 先看一个具体问题

8 个线程并发给全局统计变量 `int completed_reqs = 0;` 各加 100,000 次，最终结果却远小于 800,000：
- 因为一条 `completed_reqs++` 在汇编里是 **3 条非原子指令**：`LOAD 进寄存器 → ADD 1 → STORE 回内存`。两线程同时读到 `100`，各自加 1 后都写回 `101`，硬生生丢掉 1 次增量。

## 2. 它是怎么工作的？

### 2.1 `std::atomic` 与硬件原子指令

对单个整型或指针，`std::atomic<T>` 直接编译成 CPU 单条硬件原子指令（如 x86 `lock xadd` / `lock cmpxchg`），完全在用户态执行，无需像 `mutex` 那样竞争失败时陷入内核挂起线程。

> **必踩误区**：单个原子操作是原子的，但**两个独立的原子操作拼在一起绝不是原子的**！例如 `if (cnt.load() > 0) cnt.fetch_sub(1);`——在 `load` 和 `fetch_sub` 的缝隙间，`cnt` 可能已经被别的线程减成 0，导致下溢成负数！正确做法是用 **CAS 循环**。

### 2.2 CAS（Compare-And-Swap）循环套路

`target.compare_exchange_weak(expected, desired)` 的语义：
- 如果 `target == expected`：原子改成 `desired`，返回 `true`；
- 否则：把 `target` 的当前真实值**自动写回 `expected`**，返回 `false`（外层 `while` 拿着最新值重试）。
- **`weak` vs `strong`**：在 ARM/LL-SC 架构上，`weak` 允许偶发伪失败（Spurious Failure）但指令更省；**写在 `while` 循环里一律用 `weak`**，单次判断不循环时才用 `strong`。

### 2.3 无锁链表的经典杀手：ABA 问题

```text
无锁栈初始:  head -> A -> B -> C
1. 线程1 准备 pop(A): 读到 head=A, next=B，正准备 CAS(head, A -> B) 时被 OS 切走！
2. 线程2 趁机执行: pop(A) -> pop(B) -> 释放 B -> 又把复用的同地址节点 A push 回栈顶！
   此时栈变成: head -> A -> D（B 早被删了！）
3. 线程1 恢复执行 CAS(head, A -> B): 一看 head 还是 A，CAS 竟然成功了！
   结果 head 指向了已被释放的悬空节点 B ──▶ 内存损坏崩溃！
```

- **标准解法**：给指针绑一个单调递增的 **版本号（Tagged Pointer：`{ptr, version}`）**，每次修改 `version++`，用双字 CAS（128-bit `cmpxchg16b`）同时比对指针与版本号，让 `A(v1) != A(v2)`。

## 3. 最小代码：CAS 安全递减（绝不下溢）与无锁求最大值

```cpp
#include <atomic>

// ✅ 安全扣减配额：永不出现负值（替代错误的 load + fetch_sub）
bool try_consume(std::atomic<int>& quota, int cost) {
    int cur = quota.load(std::memory_order_relaxed);
    while (cur >= cost) {
        if (quota.compare_exchange_weak(cur, cur - cost, std::memory_order_relaxed)) {
            return true;
        }
        // 失败时 cur 已被自动刷新为最新的 quota，继续判断 cur >= cost
    }
    return false;
}
```

## 4. 合上笔记自测

- [ ] 为什么 `if (quota.load() >= cost) quota.fetch_sub(cost);` 在多线程下是错的？
- [ ] `compare_exchange_weak` 相比 `compare_exchange_strong` 有什么区别，分别在什么场景用？
- [ ] 请用 3 步口述无锁栈里 ABA 问题是如何导致悬空指针崩溃的，以及版本号（Tagged Pointer）为什么能解决它。
