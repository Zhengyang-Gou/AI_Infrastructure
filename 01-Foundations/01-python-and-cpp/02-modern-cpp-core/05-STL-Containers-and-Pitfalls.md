---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 02-modern-cpp-core
done: false
---

# 05 · 常用 STL 容器布局与坑

> **这一篇学完要搞懂：** `vector`、`list`、`unordered_map` 底层内存长什么样，为什么 `vector` 扩容会导致迭代器/指针悬空，以及热路径里 `reserve` 和 `emplace_back` 省掉了什么。

## 1. 先看一个具体问题

你在调度循环里存了一组请求：`std::vector<Request> reqs;`。你拿了一个指针 `Request* p = &reqs[0];`，接着又执行了一次 `reqs.push_back(new_req);`，随后访问 `p->id`——程序随机崩了：

- 因为 `push_back` 时 `size == capacity`，`vector` 申请了一块 **1.5x/2x 大小的新连续内存**，把旧元素搬过去并释放了旧内存，原来的指针 `p` 和所有迭代器**瞬间全部失效（悬空指针）**！

## 2. 它是怎么工作的？

### 2.1 `std::vector`：连续数组（Cache 局部性之王）

```text
[ elem 0 | elem 1 | elem 2 | 空槽 | 空槽 ]   size = 3, capacity = 5
▲ 连续物理内存，CPU 硬件预取器（Prefetcher）全速命中
```

- **扩容代价**：超过 `capacity` 会 `malloc` 新空间 + 移动/拷贝所有旧元素 + `free` 旧空间（摊还 O(1)，但单次会引起延迟抖动）。
- **两个热路径好习惯**：
  1. 预知大概数量时提前 **`v.reserve(N)`**，彻底消除中途扩容和指针失效。
  2. 用 **`v.emplace_back(args...)`** 在容器末尾原地构造对象，省掉 `push_back(T(args...))` 产生的临时对象构造与移动/析构。

### 2.2 `std::list` vs `std::unordered_map`

- **`std::list`（双向链表）**：每个节点独立 `new` 分配，内存极度分散（Cache 很不友好），但**任意位置插入/删除/移动（`splice`）都是 O(1) 且不使其他节点迭代器失效**——所以它天生适合实现 LRU。
- **`std::unordered_map`（链地址法哈希表）**：平均 O(1)，但桶数组 + 链表节点指针跳转导致 Cache Miss 高；负载因子超阈值触发 **rehash** 会引起延迟尖刺（提前 `reserve(N)` 可避免）。

## 3. 容易混的概念对比

| 容器 | 内存布局 | 查/插复杂度 | 插入时迭代器是否失效 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| **`vector`** | 连续数组（Cache 最优） | 随机访问 O(1)，尾插摊还 O(1) | **扩容时全部失效** | Token 列表、BlockTable、批次缓冲 |
| **`deque`** | 分段固定块数组 | 头尾增删 O(1) | 迭代器可能失效，指针引用不失效 | 请求等待队列（`std::queue` 默认底层） |
| **`list`** | 离散双向链表节点 | 已知迭代器增删 O(1) | **不失效** | LRU / FreeQueue |
| **`unordered_map`** | 桶数组 + 冲突链表 | 平均 O(1)，最坏 O(N) | **rehash 时迭代器失效**（节点引用不失效） | Request ID 映射、Prefix Hash 表 |

## 4. 最小代码：`reserve` + `emplace_back` 避免扩容与拷贝

```cpp
#include <string>
#include <vector>

struct Req {
    int id;
    std::string prompt;
    Req(int i, std::string p) : id(i), prompt(std::move(p)) {}
};

void build_batch(size_t batch_size) {
    std::vector<Req> batch;
    batch.reserve(batch_size);                  // 一次分配到位，全程零扩容
    for (size_t i = 0; i < batch_size; ++i) {
        batch.emplace_back(static_cast<int>(i), "hello"); // 原地构造，无临时对象
    }
}
```

## 5. 合上笔记自测

- [ ] 为什么在已知元素数量时要调用 `vector::reserve(N)` 而不是 `resize(N)`？两者的区别是什么？
- [ ] `vector` 元素个数很少（比如几百个）时，为什么线性遍历 `vector` 往往比查 `unordered_map` 还要快？
- [ ] 在 `vector` 里 `push_back` 触发扩容时，如果元素类的移动构造函数**没有标记 `noexcept`**，`vector` 会退化成移动还是拷贝？为什么？
