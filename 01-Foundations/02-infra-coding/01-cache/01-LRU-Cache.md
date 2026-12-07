---
module: 01-Foundations
submodule: 02-infra-coding
topic: 01-cache
done: false
---

# 01 · LRU 缓存

> **这一篇学完要搞懂：** 怎么用哈希表 + 双向链表在 O(1) 完成 LRU 的查、改、淘汰，以及多线程下为什么 `get` 也不能只加读锁。

## 1. 先看一个具体问题

vLLM 的 Prefix Cache 缓存了几万个历史 KV Block，显存不够时要立刻淘汰**最久没被访问的空闲块**——查找、刷新热点、淘汰尾部都必须是 **O(1)**。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

```text
unordered_map<Key, Iterator>         std::list (front=最新, back=最久未用)
  A ────────────────────┐
  B ────────────┐       ▼
                ▼    ┌─────┐    ┌─────┐
           front ──▶ │  B  │ ◀▶ │  A  │ ◀── back (淘汰点)
                     └─────┘    └─────┘
```

**手推一遍（容量 = 2）：**
1. `put(A,1)`、`put(B,2)` → 链表 `[B, A]`。
2. `get(A)` 命中 → 把 `A` 挪到表头，链表变 `[A, B]`。
3. `put(C,3)` 满容 → 删表尾 `B`（同步从哈希表删 `B`），插 `C` 到表头 → `[C, A]`。

## 3. 容易混的点与并发改造

- **必须双向链表**：删除任意命中节点时需要 O(1) 拿到前驱指针。
- **并发改造**：因为 `get()` 也要把节点挪到表头（**修改了链表**），不能用 `shared_lock` 读锁；高并发场景把 Key 按 Hash 分成 16/64 个桶，每个桶独立一把锁（**Sharded LRU**）。

## 4. 核心代码实现（C++17）

```cpp
#include <list>
#include <unordered_map>

class LRUCache {
    size_t cap_;
    std::list<std::pair<int, int>> lru_;
    std::unordered_map<int, decltype(lru_)::iterator> map_;

public:
    explicit LRUCache(size_t cap) : cap_(cap) {}

    int get(int key) {
        auto it = map_.find(key);
        if (it == map_.end()) return -1;
        lru_.splice(lru_.begin(), lru_, it->second); // O(1) 移到表头且迭代器不失效
        return it->second->second;
    }

    void put(int key, int val) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = val;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        if (lru_.size() == cap_) {
            map_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, val);
        map_[key] = lru_.begin();
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么 `std::list::splice` 移动节点后，`unordered_map` 里存的迭代器不会失效？
- [ ] vLLM 的 Prefix Cache 淘汰和标准 LRU 有什么关键区别？（提示：活跃请求正在引用的块 `ref_count > 0` 不能被淘汰）
