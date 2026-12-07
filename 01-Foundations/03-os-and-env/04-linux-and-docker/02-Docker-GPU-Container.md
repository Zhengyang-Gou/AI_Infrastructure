---
module: 01-Foundations
submodule: 03-os-and-env
topic: 04-linux-and-docker
done: false
---

# 02 · Docker GPU 容器常用命令

> **这一篇学完要搞懂：** 用 Docker 复现 vLLM / SGLang / TensorRT-LLM 多卡环境时的必备参数，尤其是为什么不加 `--ipc=host` 跑多卡几乎必崩。

## 1. 推理开发标准启动模板

```bash
docker run -it --rm \
  --gpus all \                      # 透传宿主机 GPU（需 nvidia-container-toolkit）
  --ipc=host \                      # ⚠️ 必加！共享宿主机 /dev/shm，防 NCCL/PyTorch 共享内存不足崩
  --network=host \                  # 复用宿主机网络（方便测试端口与多机通信）
  -v /data/models:/models:ro \      # 只读挂载本地模型权重
  -v $(pwd):/workspace \            # 挂载当前工作目录
  vllm/vllm-openai:latest bash
```

> **高频坑**：Docker 默认只给 `/dev/shm` 分配 **64MB**！多卡 NCCL 共享内存通信或 PyTorch 多进程会直接报 `Bus error` 或 `shm exhausted`，务必加 **`--ipc=host`** 或 **`--shm-size=16g`**。

## 2. 日常容器与镜像命令速查

```bash
docker ps                           # 查看运行中容器（加 -a 看所有）
docker exec -it <id> bash           # 进入运行中容器调试
docker logs -f --tail 100 <id>      # 实时追踪容器日志
docker images                       # 查看本地镜像
docker build -t my-vllm:dev .       # 基于当前目录 Dockerfile 构建镜像
docker system df                    # 查看镜像/容器/缓存占用的磁盘空间
```

## 3. 自测

- [ ] 启动多卡 GPU 容器时，`--gpus all`、`--ipc=host`、`-v /models:/models:ro` 各自起什么作用？
- [ ] 为什么在容器里跑 PyTorch 多进程或 NCCL 时经常突然报 `SIGBUS (Bus error)`？怎么解决？
