---
module: 01-Foundations
submodule: 03-os-and-env
topic: 03-io-multiplexing
done: false
---

# 02 · LT vs ET 与非阻塞读写循环

> **这一篇学完要搞懂：** `epoll` 水平触发（LT）与边缘触发（ET）的区别，以及为什么 ET 模式必须配合非阻塞 Socket 一直读到 `EAGAIN`。

## 1. 先看一个具体问题

Socket 内核接收缓冲区一次收到了 4KB 数据，你的程序开启了 `EPOLLET`（边缘触发），但每次只 `read()` 了 1KB 就回到了 `epoll_wait()`——结果**剩下的 3KB 数据永久卡死在缓冲区里，再也不会收到任何通知**！

## 2. 它是怎么工作的？

- **LT（Level-Triggered，水平触发，默认）**：只要缓冲区**还有未读数据**，每次 `epoll_wait` 都会持续提醒你。容错率高，不易漏数据。
- **ET（Edge-Triggered，边缘触发）**：只在缓冲区状态**从无到有（或新数据到达）的一瞬间通知一次**，大幅减少重复唤醒。
  - **ET 两条铁律**：
    1. Socket 必须设为 **非阻塞（`O_NONBLOCK`）**（否则最后一次没数据时 `read` 会把整个事件循环卡死）；
    2. 收到通知后必须用 `while` 循环把缓冲区**彻底读干，直到返回 `-1` 且 `errno == EAGAIN / EWOULDBLOCK`**。

## 3. LT vs ET 对比

| 模式 | 通知条件 | 性能与复杂度 | 必备配合 |
| :--- | :--- | :--- | :--- |
| **LT（默认）** | 缓冲区非空就一直通知 | 唤醒次数稍多，代码简单不易错 | 阻塞/非阻塞均可（推荐非阻塞） |
| **ET（边缘）** | 状态变化仅通知一次 | 减少无效唤醒，吞吐上限更高 | **强制 `O_NONBLOCK` + 循环读到 `EAGAIN`** |

## 4. 最小代码：ET 模式非阻塞读取骨架

```c
while (1) {
    ssize_t n = read(fd, buf, sizeof(buf));
    if (n > 0) {
        process_bytes(buf, n);
    } else if (n == 0) {
        close(fd); break;               // 对端关闭连接
    } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) break; // 本轮数据已读干
        handle_error(fd); break;
    }
}
```

## 5. 合上笔记自测

- [ ] 如果 ET 模式下用了阻塞 Socket 并写 `while (read(...) > 0)` 循环读干数据，会发生什么灾难？
- [ ] 为什么 Nginx、Netty、Redis/高吞吐网络框架在追求极限并发时偏好 ET（或非阻塞循环）？
