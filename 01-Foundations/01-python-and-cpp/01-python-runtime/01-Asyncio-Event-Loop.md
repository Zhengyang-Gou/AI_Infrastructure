---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 01-python-runtime
done: false
---

# 01 · asyncio 事件循环

> **这一篇学完要搞懂：** `asyncio` 为什么能用单线程扛住上千条 SSE 流式连接，以及为什么在 `async` 函数里写同步阻塞代码会让整台服务卡死。

## 1. 先看一个具体问题

FastAPI 推理入口同时涌入 100 个用户请求。如果你在 `async def generate()` 里直接调了同步的 `tokenizer.encode()` 或同步 `time.sleep(0.5)`：

- 不是 100 个请求一起变慢，而是 **第 1 个请求占死单线程事件循环，后 99 个请求连连接响应都发不出去**，TTFT 瞬间暴涨。

## 2. 它是怎么工作的？

`asyncio` = **单线程 + 协作式调度 + 底层 `epoll`**。协程只有在遇到 `await`（等网络、等 ZMQ 回包）时才主动交出 CPU 控制权：

```text
请求1 ──[解析参数]── await 等回包(挂起) ────────────────[流式返回]
请求2 ───────────────[解析参数]── await 等回包(挂起) ──────[流式返回]
                         ▲
         这里一旦插入同步 CPU/IO 阻塞，事件循环无法切换，后面全饿死
```

## 3. 容易混的概念对比

| 机制 | 切换方式 | 擅长场景 | 致命怕什么 |
| :--- | :--- | :--- | :--- |
| **`asyncio` 协程** | 用户态 `await` 主动让出 | 高并发网络 IO（数千 SSE 连接） | 同步阻塞调用、纯 Python 重计算 |
| **`threading` 线程** | 内核抢占式调度 | 阻塞型 IO、已释放 GIL 的 C++ 扩展 | 线程过多吃栈内存；纯 Python 受 GIL 限制 |

## 4. 最小代码：阻塞 vs 正确挂起

```python
import asyncio, time

async def bad():
    time.sleep(0.5)         # ❌ 同步阻塞，4 个并发耗时 ~2.0s

async def good():
    await asyncio.sleep(0.5) # ✅ 主动挂起，4 个并发耗时 ~0.5s

async def main():
    t0 = time.perf_counter()
    await asyncio.gather(*(bad() for _ in range(4)))
    print(f"bad:  {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    await asyncio.gather(*(good() for _ in range(4)))
    print(f"good: {time.perf_counter() - t0:.2f}s")

asyncio.run(main())
```

## 5. 合上笔记自测

- [ ] `asyncio` 本质是单线程的，它靠什么同时服务几千个流式 HTTP 连接？
- [ ] 在推理 API Server 里，分词（Tokenization）或后处理如果耗时较长，为什么不能直接同步跑在事件循环里？
