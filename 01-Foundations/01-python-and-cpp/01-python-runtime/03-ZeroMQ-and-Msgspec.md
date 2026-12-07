---
module: 01-Foundations
submodule: 01-python-and-cpp
topic: 01-python-runtime
done: false
---

# 03 · ZeroMQ 与 msgspec 序列化

> **这一篇学完要搞懂：** vLLM V1 和 SGLang 为什么统一抛弃 `multiprocessing.Queue + pickle`，改用 **ZeroMQ（`ipc://`）+ `msgspec`** 连接 API Server 与 EngineCore，以及多帧零拷贝传输的底层细节。

## 1. 先看一个具体问题

一台 8 卡推理服务每秒产出 5,000 个流式 Token，API Server 进程与 EngineCore 进程之间每秒要收发数万条小消息（新请求入队、Abort 取消信号、每步采样回传的 `EngineCoreOutputs`）。如果用 Python 默认的 `mp.Queue`：
- 每次 `put()` 都要用 `pickle` 把 Python 对象递归打包，CPU 开销高且制造海量短命小对象触发 GC 停顿；
- 底层走内核 Pipe 阻塞读写，和 API Server 的 `asyncio` 事件循环格格不入。

## 2. 它是怎么工作的？

### 2.1 ZeroMQ（无 Broker 异步消息队列）

```text
API Server (asyncio)                     EngineCore 进程 (独立主循环)
  zmq.asyncio DEALER/PUSH ──ipc://sock──▶ ROUTER/PULL (收新请求)
  zmq.asyncio PULL        ◀──ipc://sock── PUSH        (回传每步 token_id)
                             ▲
                 C++ 后台 IO 线程自动处理收发缓冲与 epoll，
                 本机走 Unix Domain Socket (ipc://) 彻底绕过 TCP 协议栈！
```

- **核心 Socket 模式**：
  - `PUSH / PULL`：单向流水线（如 EngineCore 往 API Server 持续推 Token 输出）。
  - `ROUTER / DEALER`：全双工异步多对多路由（支持多个 API Server 前端并发对接 EngineCore）。
- **多帧发送（Multipart `send_multipart(..., copy=False)`）**：把元数据头和大字节数组（如图像像素/序列化的 buffer）拆成多个 Frame 发送，`copy=False` 跳过 ZMQ 内部拷贝直接交给底层发送。

### 2.2 `msgspec` 替代 `json` / `pickle`

| 序列化方案 | 底层实现 | 吞吐速度（相对参考） | 工程特点 |
| :--- | :--- | :--- | :--- |
| **`json`** | 文本解析 | 1x（最慢） | 需转 UTF-8 文本，不支持原始字节/数组 |
| **`pickle`** | Python 对象图递归 | ~2–3x | 不安全、产生大量临时对象、反序列化慢 |
| **`msgspec`（MessagePack）** | **C 扩展 + 强类型 Struct** | **10x–30x** | 极低分配开销，原生支持 `memoryview` 零拷贝字节切片 |

## 3. 本仓库源码锚点

- 可直接对照 [repos/vllm/vllm/v1/engine/core_client.py](../../../repos/vllm/vllm/v1/engine/core_client.py) 中 `AsyncMPClient` 如何用 `zmq.asyncio` 的 `ROUTER/DEALER` 与 `msgspec` 编解码器实现 API Server ↔ EngineCore 解耦。

## 4. 最小代码：`msgspec.Struct` + ZMQ `ipc://`

```python
import msgspec, zmq

class StepOutput(msgspec.Struct):
    req_id: str
    token_ids: list[int]

enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder(StepOutput)

ctx = zmq.Context()
push = ctx.socket(zmq.PUSH); push.bind("ipc:///tmp/vllm_demo.sock")
pull = ctx.socket(zmq.PULL); pull.connect("ipc:///tmp/vllm_demo.sock")

push.send(enc.encode(StepOutput(req_id="r1", token_ids=[42, 99])), copy=False)
msg = dec.decode(pull.recv())
print(msg)  # StepOutput(req_id='r1', token_ids=[42, 99])
```

## 5. 合上笔记自测

- [ ] 本机跨进程通信时，ZMQ 的 `ipc://` 相比 `tcp://127.0.0.1` 省掉了内核里的哪几层开销？
- [ ] `msgspec.Struct` 为什么比普通 Python `dataclass + pickle` 快一个数量级？
- [ ] 在 ZMQ 发送大字节缓冲区时，`copy=False` 省掉了哪一次拷贝？使用它时对原缓冲区的生命周期有什么约束？
