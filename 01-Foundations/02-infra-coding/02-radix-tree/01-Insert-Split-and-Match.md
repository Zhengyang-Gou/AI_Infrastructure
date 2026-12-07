---
module: 01-Foundations
submodule: 02-infra-coding
topic: 02-radix-tree
done: false
---

# 01 · 插入、节点分裂与最长前缀匹配

> **这一篇学完要搞懂：** Radix Tree 如何把普通 Trie 的线性长链压缩成一条边，以及新序列部分匹配时如何正确分裂节点。

## 1. 先看一个具体问题

Agent 多轮对话里，很多请求共享几千个 token 的 System Prompt：
- 用普通 Trie（每层 1 个 token）：深度高达数千层，指针跳转和内存碎片严重；
- **Radix Tree（基数树）**：把无分叉的连续 token 压缩在一条边上，支持任意 token 粒度的最长前缀匹配（SGLang `RadixAttention` 核心）。

## 2. 它是怎么工作的？（结构图 + 3 步手推）

每个节点存：`key`（该边代表的 token 切片）、`children[first_token]`、`parent`。

**手推一遍：**
1. 插入 `[1, 2, 3, 4]` → `root -> [1, 2, 3, 4]`。
2. 插入 `[1, 2, 5, 6]` → 与 `[1, 2, 3, 4]` 公共前缀为 `[1, 2]` → **分裂原节点**！
   ```text
   root ──▶ [1, 2]
              ├── 3: [3, 4]
              └── 5: [5, 6]
   ```
3. 匹配 `[1, 2, 5, 9]` → 走完 `[1, 2]`，进入 `[5, 6]` 仅匹配前 1 个 token `5` → **分裂 `[5, 6]` 为 `[5] -> [6]`**，命中长度 3（复用 `[1, 2, 5]`）。

## 3. 与 vLLM 分块哈希对比

| 维度 | Radix Tree（SGLang） | 分块哈希（vLLM APC） |
| :--- | :--- | :--- |
| **匹配粒度** | 单 token（任意长度） | 固定 Block Size（如 16 tokens） |
| **核心操作** | 沿树匹配 + 节点分裂 | 链式 Block Hash O(1) 查表 |

## 4. 核心代码实现（Python 精简版）

```python
from dataclasses import dataclass, field

@dataclass
class RadixNode:
    key: list[int] = field(default_factory=list)
    children: dict[int, "RadixNode"] = field(default_factory=dict)
    parent: "RadixNode | None" = None

def cpl(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n

class RadixTree:
    def __init__(self):
        self.root = RadixNode()

    def _split(self, node: RadixNode, k: int) -> RadixNode:
        top = RadixNode(key=node.key[:k], parent=node.parent)
        node.key = node.key[k:]
        top.children[node.key[0]] = node
        node.parent.children[top.key[0]] = top
        node.parent = top
        return top

    def insert(self, tokens: list[int]) -> RadixNode:
        node, i = self.root, 0
        while i < len(tokens):
            ch = tokens[i]
            if ch not in node.children:
                child = RadixNode(key=tokens[i:], parent=node)
                node.children[ch] = child
                return child
            child = node.children[ch]
            k = cpl(child.key, tokens[i:])
            if k < len(child.key):
                child = self._split(child, k)
            node, i = child, i + k
        return node
```

## 5. 合上笔记自测

- [ ] `_split(node, k)` 时，原父节点 `node.parent.children` 里需要修改哪个 key 对应的指针？
- [ ] 如果一条序列完全是已有某条边的真前缀（如已有 `[1,2,3,4]`，新来 `[1,2]`），上面的 `insert` 会怎么处理？
