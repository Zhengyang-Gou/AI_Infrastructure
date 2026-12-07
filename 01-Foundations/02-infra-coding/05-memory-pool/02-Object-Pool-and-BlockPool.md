---
module: 01-Foundations
submodule: 02-infra-coding
topic: 05-memory-pool
done: false
---

# 02 · 对象池与 vLLM BlockPool 对比

> **这一篇学完要搞懂：** 怎么在固定块内存池上用 Placement New 做出泛型 C++ 对象池，以及为什么 vLLM 管理 GPU KV 显存块不能用嵌入式 FreeList 而要改成外置元数据池。

## 1. 先看一个具体问题

1. **C++ 对象池**：`FixedBlockPool` 只返回原始字节 `void*`，如果直接 `static_cast<T*>(ptr)` 当对象用，构造函数根本没执行（成员全是未初始化垃圾值）。
2. **GPU 显存块池**：GPU HBM 里的物理块，CPU 不能直接解引用往里面写 `next` 指针。

## 2. 它是怎么工作的？

### 2.1 C++ 对象池：Placement New + 显式析构

把“内存分配”与“对象构造/析构”拆成两步：
- `acquire(args...)`：从 `FixedBlockPool` 拿一块 `void* ptr` → `return new (ptr) T(args...);`（在指定地址原地构造，零 `malloc`）。
- `release(T* obj)`：先显式调 **`obj->~T()`** 释放对象内部资源，再把 `obj` 归还给 `FixedBlockPool`。

### 2.2 对比 vLLM `BlockPool`（外置元数据管理 GPU 块）

```text
CPU 侧元数据数组:  blocks[0..N-1] (每个 KVCacheBlock 存 block_id, ref_cnt, hash, prev, next)
                      │  空闲块 (ref_cnt==0) 串进 CPU 侧 FreeQueue（双向链表支持 LRU 驱逐）
                      ▼  通过整数 block_id 间接寻址
GPU 侧 HBM 张量:   kv_cache[layer][2][num_blocks, block_size, num_kv_heads, head_dim]
```

## 3. 三种分配器对比

| 分配器 | 管理粒度 | 元数据位置 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **嵌入式 FreeList** | 固定字节块 | 写在空闲块自身内部 | CPU 高频对象池、网络包缓冲 |
| **vLLM `BlockPool`** | 固定 KV Block | **外置 CPU 元数据数组** + 双向链表 | 管理 GPU HBM 显存块（支持引用计数 + Prefix 驱逐） |
| **PyTorch Caching Allocator** | 变长 Tensor | 外置红黑树/分桶空闲表 | 尺寸不固定的模型激活与临时张量 |

## 4. 最小代码：泛型 `ObjectPool<T>` 骨架

```cpp
#include <utility>

template <typename T>
class ObjectPool {
    FixedBlockPool pool_; // 见 01-Fixed-Block-FreeList.md
public:
    explicit ObjectPool(size_t count) : pool_(sizeof(T), count) {}

    template <typename... Args>
    T* acquire(Args&&... args) {
        void* mem = pool_.allocate();
        return mem ? new (mem) T(std::forward<Args>(args)...) : nullptr; // Placement New
    }

    void release(T* obj) {
        if (!obj) return;
        obj->~T();        // 显式析构（不 free 内存）
        pool_.deallocate(obj);
    }
};
```

## 5. 合上笔记自测

- [ ] 如果在 `ObjectPool::release` 里忘了调 `obj->~T()`，而 `T` 内部含有一个 `std::string` 或 `std::vector`，会发生什么？
- [ ] 为什么 vLLM `BlockPool` 的空闲队列要用双向链表（而不是单向 FreeList）？
