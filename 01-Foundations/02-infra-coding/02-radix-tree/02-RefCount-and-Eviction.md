---
module: 01-Foundations
submodule: 02-infra-coding
topic: 02-radix-tree
done: false
---

# 02 · 引用计数加锁与自底向上淘汰

> **这一篇学完要搞懂：** 显存紧张时 Radix Tree 怎么既保证**正在跑的请求前缀绝对不被删**，又能按 LRU 回收空闲前缀的 KV 显存。

## 1. 先看一个具体问题

请求 R1 正在使用前缀 `root -> [1,2] -> [3,4]` 做 Decode，此时显存告急需要腾出 4 个 token 的 KV 槽位：
- 绝不能把 R1 正在用的 `[3,4]` 删掉；
- 也不能直接删掉中间节点 `[1,2]`（否则它的子节点 `[5,6]` 的前缀上下文就断了！）。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

每个节点维护 **`lock_ref`（活跃引用计数）** 和 **`last_access`（最近访问时间）**：

```text
root
 └── [1,2] (lock_ref=1)            <-- 有活跃子请求 R1，不可删
       ├── [3,4] (lock_ref=1, R1)  <-- R1 占用中，不可删
       └── [5,6] (lock_ref=0, t=1) <-- 空闲叶子，可被 LRU 淘汰！
```

**手推 3 条规则：**
1. **加锁（请求开始使用前缀）**：从匹配到的节点沿 `parent` 一直走到 `root`，整条路径所有节点 `lock_ref += 1` 并刷新 `last_access`。
2. **解锁（请求结束）**：沿同一条路径 `lock_ref -= 1`。
3. **淘汰（Evict `need_tokens`）**：
   - 把所有 **`children` 为空且 `lock_ref == 0`** 的叶子放进最小堆（按 `last_access` 排序）；
   - 弹出最老的叶子，释放其 KV 显存，从父节点 `children` 中移除；
   - 如果父节点因此变成新叶子且 `lock_ref == 0`，立刻推入最小堆继续淘汰，直到腾够显存。

## 3. 容易混的点

| 细节 | 正确做法 | 常见错误 |
| :--- | :--- | :--- |
| **加锁范围** | 从命中节点一直锁到 `root` 整条路径 | 只锁叶子节点（导致节点分裂或父路径状态错乱） |
| **淘汰顺序** | 仅从 `lock_ref == 0` 的**叶子**自底向上删 | 直接删中间节点导致子树前缀断裂 |

## 4. 核心代码实现（Python 淘汰核心逻辑）

```python
import heapq

def inc_lock_ref(node, delta: int):
    while node.parent is not None:       # 不锁 root
        node.lock_ref += delta
        node = node.parent

def evict(root, num_tokens: int) -> int:
    # 1. 收集所有空闲叶子节点进最小堆 (last_access, id, node)
    leaves = []
    stack = list(root.children.values())
    while stack:
        cur = stack.pop()
        if not cur.children:
            if cur.lock_ref == 0:
                heapq.heappush(leaves, (cur.last_access, id(cur), cur))
        else:
            stack.extend(cur.children.values())

    # 2. 自底向上按 LRU 逐个删叶子
    freed = 0
    while freed < num_tokens and leaves:
        _, _, leaf = heapq.heappop(leaves)
        if leaf.lock_ref > 0:
            continue
        freed += len(leaf.key)
        parent = leaf.parent
        del parent.children[leaf.key[0]]
        if parent is not root and not parent.children and parent.lock_ref == 0:
            heapq.heappush(leaves, (parent.last_access, id(parent), parent))
    return freed
```

## 5. 合上笔记自测

- [ ] 删掉一个叶子节点后，什么条件下它的父节点会变成新的候选淘汰节点？
- [ ] 当节点发生分裂 `_split(node, k)` 时，新拆出来的上半段节点的 `lock_ref` 和 `last_access` 应该怎么继承？
