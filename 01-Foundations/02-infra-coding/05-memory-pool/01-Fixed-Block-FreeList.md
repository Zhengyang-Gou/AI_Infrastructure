---
module: 01-Foundations
submodule: 02-infra-coding
topic: 05-memory-pool
done: false
---

# 01 · 固定块内存池（FreeList）

> **这一篇学完要搞懂：** 怎么用「预分配连续数组 + 嵌入式空闲链表」做到严格 O(1)、零系统调用、无外部碎片的线程安全固定块分配器。

## 1. 先看一个具体问题

高频服务每秒申请释放上万个同尺寸数据包/节点。如果每次直接 `new/delete`（或 `cudaMalloc/cudaFree`），不仅有锁竞争和系统调用开销，还容易留下大量外部碎片。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

把“下一个空闲块指针”直接写在空闲块自身前 8 个字节（**Intrusive FreeList，零额外元数据内存**）：

```text
连续预分配内存 (block_size >= sizeof(void*)):
  ┌──────────┬──────────┬──────────┬──────────┐
  │ Slot 0   │ Slot 1   │ Slot 2   │ Slot 3   │
  │ next=S1  │ next=S2  │ next=S3  │ next=null│
  └──────────┴──────────┴──────────┴──────────┘
       ▲
   free_head_
```

**手推一遍：**
1. `allocate()`：返回 `free_head_`（Slot 0），`free_head_ = Slot 0->next`（Slot 1）→ O(1)。
2. `allocate()`：返回 Slot 1，`free_head_ = Slot 2` → O(1)。
3. `deallocate(Slot 0)`：头插法 `Slot 0->next = Slot 2; free_head_ = Slot 0` → O(1)。

## 3. 核心代码实现（C++17 线程安全）

```cpp
#include <algorithm>
#include <cstddef>
#include <mutex>
#include <vector>

class FixedBlockPool {
    struct Node { Node* next; };
    size_t block_size_;
    std::vector<std::byte> storage_;
    Node* free_head_ = nullptr;
    std::mutex mu_;

public:
    FixedBlockPool(size_t block_size, size_t count)
        : block_size_(std::max(block_size, sizeof(Node))),
          storage_(block_size_ * count) {
        for (size_t i = 0; i < count; ++i) {
            auto* n = reinterpret_cast<Node*>(storage_.data() + i * block_size_);
            n->next = free_head_;
            free_head_ = n;
        }
    }

    void* allocate() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!free_head_) return nullptr;
        Node* n = free_head_;
        free_head_ = n->next;
        return n;
    }

    void deallocate(void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto* n = static_cast<Node*>(ptr);
        n->next = free_head_;
        free_head_ = n;
    }
};
```

## 4. 合上笔记自测

- [ ] 如果同一个指针被错误地 `deallocate` 两次（Double Free），FreeList 会出现什么灾难（环）？怎么加防呆校验？
- [ ] 为什么每个块的大小不仅要 `>= sizeof(void*)`，还要向上对齐到 `alignof(std::max_align_t)` 或 `alignof(T)`？
