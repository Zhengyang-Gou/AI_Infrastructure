---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 03 · 内存对齐与 Cache Line 伪共享

> **这一篇学完要搞懂：** 结构体字段顺序怎么影响内存体积，以及多线程里两个毫不相干的原子变量为什么会因为落在同一条 64B Cache Line 里而互相拖慢 10 倍。

## 1. 先看一个具体问题

你在无锁队列里定义了 `std::atomic<size_t> head{0};` 和 `std::atomic<size_t> tail{0};`，线程 A 只改 `tail`，线程 B 只改 `head`——两者明明没有竞争同一个变量，压测吞吐却惨不忍睹：

- 因为 `head`（8B）和 `tail`（8B）在内存里紧挨着，落在了**同一条 64 字节的 CPU Cache Line** 中，触发了**伪共享（False Sharing）**。

## 2. 它是怎么工作的？

### 2.1 结构体内存对齐（Struct Padding）

CPU 按字长对齐访存最快，编译器会自动插入填充字节（Padding），且整个结构体大小必须是最大成员对齐值的整数倍：

```text
❌ 坏布局 (24 字节):  [ char a (1B) | 7B 空洞 | double b (8B) | char c (1B) | 7B 空洞 ]
✅ 好布局 (16 字节):  [ double b (8B) | char a (1B) | char c (1B) | 6B 尾部对齐 ]
```

> **经验**：定义高频元数据结构体时，按成员尺寸**从大到小排列**，能白省 20%~40% 内存并提升 Cache 命中率。

### 2.2 Cache Line 与伪共享（MESI 乒乓效应）

CPU 缓存一致性协议（MESI）以 **64 字节（一条 Cache Line）** 为最小同步粒度，而不是单个变量：

```text
❌ 同一 Cache Line (64B): [ head (8B) | tail (8B) | ... ]
   核0 改 tail ──▶ 核1 的整条 Cache Line 失效（必须走 L3/总线重新拉取）──▶ 乒乓抖动

✅ alignas(64) 物理隔离:  [ head (独占 64B) ] | [ tail (独占 64B) ]
   两核各改各的 Cache Line，完全零总线争抢
```

## 3. 容易混的概念对比

| 现象 | 产生原因 | 解决手段 |
| :--- | :--- | :--- |
| **内存对齐空洞（Padding）** | 字段大小混排导致编译器补空字节 | 按字段大小从大到小排布 |
| **真共享（True Sharing）** | 多线程竞争修改**同一个**变量 | 减少共享（Thread-local 聚合、分片） |
| **伪共享（False Sharing）** | 多线程修改**不同**变量，但落在同一 64B Cache Line | `alignas(64)`（C++17 可用 `std::hardware_destructive_interference_size`） |

## 4. 最小代码：防伪共享隔离头尾指针

```cpp
#include <atomic>
#include <cstddef>

struct QueuePointers {
    alignas(64) std::atomic<size_t> head{0}; // 强制按 64 字节对齐，独占一条 Cache Line
    alignas(64) std::atomic<size_t> tail{0};
};

static_assert(offsetof(QueuePointers, tail) - offsetof(QueuePointers, head) >= 64);
```

## 5. 合上笔记自测

- [ ] 结构体里放 `char, double, char` 和放 `double, char, char`，`sizeof` 分别是多少？为什么？
- [ ] 什么是 Cache Line 伪共享？为什么无锁 SPSC 队列的 `head` 和 `tail` 要加 `alignas(64)`？
