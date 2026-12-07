# 04 · Linux 排障与 Docker 速查

偏向实操的工具速查区：按真实排障和部署场景整理，遇到问题直接翻命令。

| 顺序 | 篇目 | 核心聚焦 |
| :--- | :--- | :--- |
| 01 | [Linux 与 GPU 排障速查](01-Linux-GPU-Troubleshooting.md) | `nvidia-smi topo -m`、`htop`、`free`/`dmesg`、`ss`/`lsof`、`strace` |
| 02 | [Docker GPU 容器常用命令](02-Docker-GPU-Container.md) | `--gpus all`、`--ipc=host`（`/dev/shm` 避坑）、挂载与容器调试 |

---

[上一专题：03 · IO 多路复用与 epoll](../03-io-multiplexing/README.md) · [返回 03 · 操作系统与工程环境](../README.md)
