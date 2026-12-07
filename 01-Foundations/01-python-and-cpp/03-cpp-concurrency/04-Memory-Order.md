---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 03-cpp-concurrency
done: false
---

# 04 · 内存序（Memory Order）与指令重排

> **这一篇学完要搞懂：** 为什么“两线程各写一个变量再读对方”竟然能同时读出 `(0, 0)`，以及在真实无锁代码里 `relaxed`、`acquire-release`、`seq_cst` 三种内存序到底怎么选。

## 1. 先看一个反直觉反例（StoreLoad 重排）

初始 `x = 0, y = 0`，两个线程同时跑：

```cpp
// 线程 1                          // 线程 2
x.store(1, memory_order_relaxed);  y.store(1, memory_order_relaxed);
r1 = y.load(memory_order_relaxed); r2 = x.load(memory_order_relaxed);
```

直觉上，无论两条线程怎么交错执行，`x=1` 或 `y=1` 总有一个先发生，不可能同时读出 `r1 == 0 && r2 == 0`——**错！在真实 CPU（包括 x86 和 ARM）上，`(r1=0, r2=0)` 经常发生！**

**根因（两层重排）**：
1. **编译器重排**：看到 `x` 和 `y` 在本线程毫无依赖，可能直接把 `load` 提到 `store` 前面；
2. **CPU Store Buffer（写缓冲）**：为了不等写穿透到 L1 Cache，CPU 先把 `x=1` 写进本核私有的 Store Buffer 就立刻继续执行下一条 `load(y)`——此时另一颗核还完全看不到 `x=1`，于是双方同时读出旧值 `0`！

## 2. 它是怎么工作的？（只需吃透 3 种内存序）

### 2.1 `memory_order_relaxed`（只保原子，不防重排）
- 仅保证当前单个变量读写不可分割，**允许编译器和 CPU 自由重排前后指令**。
- **适用**：与任何其他数据无关的纯统计计数器（如总完成请求数）、引用计数加 1（注意：引用计数减 1 释放对象时**不能**用 `relaxed`，必须用 `acq_rel` 防止析构看到旧数据！）。

### 2.2 `memory_order_release` + `memory_order_acquire`（配对单向同步）

```text
写线程 (Producer)                           读线程 (Consumer)
  data = 42;                                  while (!ready.load(acquire)) {}
  ──────────────── (release 屏障: 上面写不准往下跑)     ──────────────── (acquire 屏障: 下面读不准往上跑)
  ready.store(true, release);  ══同步建立══▶  assert(data == 42); // 100% 保证可见！
```

- **物理直觉**：
  - `release` 像一道**单向栅栏**：栅栏之前的所有普通写操作，必须全部刷出可见后，才能执行这条 `store(release)`；
  - `acquire` 是对应的**接收栅栏**：必须等 `load(acquire)` 读到最新值后，才能开始执行后面的任何读/写。
- **适用**：几乎所有无锁单向数据发布（如 SPSC Ring Buffer 的 `tail_` / `head_` 指针更新）。在 x86 上普通读写天然自带 `acquire/release` 语义（零额外硬件栅栏指令），但在 ARM 服务器（如 Grace/Graviton）上写错立刻出幽灵 Bug！

### 2.3 `memory_order_seq_cst`（默认，全局顺序一致）
- 在 `acquire/release` 基础上，强制所有核对所有 `seq_cst` 操作看到**完全一致的全局总顺序**（x86 上 `store` 会加 `mfence`/`xchg` 刷空 Store Buffer，彻底消灭开头的 `(0, 0)` 反例）。
- **适用**：拿不准的时候永远用默认 `seq_cst`，只在性能剖析确认是热点时再降级为 `acquire/release`。

## 3. 三种内存序选型速查表

| 内存序 | 防指令重排能力 | ARM / x86 额外开销 | 典型场景 |
| :--- | :--- | :--- | :--- |
| **`relaxed`** | 无 | 最低（零栅栏） | 统计计数器、`shared_ptr` 计数 `+1` |
| **`acquire` / `release`** | 配对单向同步（Happens-Before） | x86 零额外栅栏，ARM 极轻 | **SPSC Ring Buffer、标志位发布数据** |
| **`seq_cst`（默认）** | 全局全序一致 | 写操作需刷 Store Buffer | 默认安全选择、多变量强同步状态机 |

## 4. 合上笔记自测

- [ ] 为什么在开头 4 行反例里，即使两个线程在 x86 CPU 上运行，用 `relaxed` 依然可能读出 `r1 == 0 && r2 == 0`？（提示：Store Buffer）
- [ ] 在 SPSC Ring Buffer 里，为什么生产者写完 `buf[t]` 后必须用 `release` 更新 `tail_`，而不是 `relaxed`？
- [ ] 为什么 `shared_ptr` 拷贝使引用计数 `+1` 可以用 `relaxed`，但析构减到 0 销毁对象前必须用 `acq_rel`？
