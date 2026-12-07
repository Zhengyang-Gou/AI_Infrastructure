---
module: 01-Foundations
submodule: 02-infra-coding
topic: 01-cache
done: false
---

# 02 · LFU 缓存

> **这一篇学完要搞懂：** 怎么解决 LRU 怕“一次性大扫描冲刷热点”的缺陷，并用「双哈希表 + `min_freq`」实现严格 O(1) 的 LFU。

## 1. 先看一个具体问题

系统里有一条高频被复用的 System Prompt，但突然来了一批一次性超长文档请求——如果用纯 LRU，这些只用一次的新块会把真正高频的 System Prompt 全部挤出缓存（缓存污染）。LFU 改为**优先淘汰访问频次最低的项，同频次内再按 LRU 淘汰**。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

维护两张哈希表 + 一个整数 `min_freq`：

```text
key_map:   key  ──▶ list<Node>::iterator   (Node 含 key, val, freq)
freq_map:  freq ──▶ 双向链表 [最新 ... 最久未用]
min_freq:  当前存在的最小非空频次桶编号
```

**手推一遍（容量 = 2）：**
1. `put(A,1)`、`put(B,2)` → `freq=1` 桶：`[B, A]`，`min_freq = 1`。
2. `get(A)` → 把 `A` 从 `freq=1` 摘出，放进 `freq=2` 头部；`freq=1` 还有 `B`，所以 `min_freq` 仍为 `1`。
3. `put(C,3)` 满容 → 淘汰 `freq_map[min_freq=1]` 的队尾 `B`；插入新节点 `C` 到 `freq=1` 头部，**新插入节点必定令 `min_freq = 1`**。

## 3. LRU vs LFU 对比

| 维度 | LRU | LFU |
| :--- | :--- | :--- |
| **淘汰规则** | 最久未访问 | 频次最低（同频最久未访问） |
| **抗一次性大流量污染** | 弱 | 强 |
| **缺陷** | 偶发全量扫描冲刷热点 | 历史超高频但已过期的“老热点”长期霸占空间（需加衰减） |

## 4. 核心代码实现（C++17 精简骨架）

```cpp
#include <list>
#include <unordered_map>

class LFUCache {
    struct Node { int key, val, freq; };
    size_t cap_;
    int min_freq_ = 0;
    std::unordered_map<int, std::list<Node>> freq_map_;
    std::unordered_map<int, std::list<Node>::iterator> key_map_;

    void touch(std::list<Node>::iterator it) {
        int f = it->freq;
        Node node{it->key, it->val, f + 1};
        freq_map_[f].erase(it);
        if (freq_map_[f].empty()) {
            freq_map_.erase(f);
            if (min_freq_ == f) ++min_freq_;
        }
        freq_map_[f + 1].push_front(node);
        key_map_[node.key] = freq_map_[f + 1].begin();
    }

public:
    explicit LFUCache(size_t cap) : cap_(cap) {}

    int get(int key) {
        auto it = key_map_.find(key);
        if (it == key_map_.end()) return -1;
        int val = it->second->val;
        touch(it->second);
        return val;
    }

    void put(int key, int val) {
        if (cap_ == 0) return;
        if (auto it = key_map_.find(key); it != key_map_.end()) {
            it->second->val = val;
            touch(it->second);
            return;
        }
        if (key_map_.size() == cap_) {
            auto& bucket = freq_map_[min_freq_];
            key_map_.erase(bucket.back().key);
            bucket.pop_back();
            if (bucket.empty()) freq_map_.erase(min_freq_);
        }
        freq_map_[1].push_front(Node{key, val, 1});
        key_map_[key] = freq_map_[1].begin();
        min_freq_ = 1;
    }
};
```

## 5. 合上笔记自测

- [ ] 为什么不需要用一个堆来维护 `min_freq`？（提示：`touch` 时 `min_freq` 最多只加 1，新 `put` 时 `min_freq` 直接归 1）
- [ ] `put` 遇到 `cap_ == 0` 的边界条件时，如果忘了特判会发生什么？
