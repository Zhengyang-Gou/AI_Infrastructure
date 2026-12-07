---
module: 01-Foundations
submodule: 03-os-and-env
topic: 04-linux-and-docker
done: false
---

# 01 · Linux 与 GPU 排障速查

> **这一篇学完要搞懂：** 实验机部署推理引擎遇到 GPU 跑不满、显存残留、OOM、端口被占或进程卡死时，第一反应敲什么命令、看哪一列。

## 1. 高频排障对照表

| 遇到什么问题 | 敲什么命令 | 重点看输出哪一列 |
| :--- | :--- | :--- |
| **看显存占用、算力利用率与僵尸进程** | `nvidia-smi` / `watch -n 1 nvidia-smi` | `Memory-Usage`、`GPU-Util`、底部 `Processes` PID |
| **看多卡 NVLink 与 GPU–NIC 拓扑亲和性** | `nvidia-smi topo -m` | 卡间 `NV#` vs `PIX`/`PHB`/`SYS`（跨 NUMA）；NIC 是否与 GPU 同 Switch |
| **排查单核打满（Python GIL / CPU Bound）** | `htop` 或 `top -H -p <pid>` | 是否单核 100% 而其他核空闲 |
| **查内存余量与是否被 OOM Killer 干掉** | `free -h` / `dmesg -T \| grep -i oom` | `available` 剩余内存；内核 OOM 杀进程时间与目标 PID |
| **启动服务报端口被占（Address in use）** | `ss -tulpn \| grep 8000` 或 `lsof -i :8000` | 占用该端口的进程名与 PID |
| **进程卡死无日志，看阻塞在哪** | `strace -p <pid>` | 是否停在 `futex`（死锁）、`epoll_wait` 或磁盘 IO |

## 2. 磁盘与残留进程清理

```bash
df -h                               # 下载大模型权重前看磁盘余量
du -sh * | sort -hr | head -n 10    # 找最占空间的目录（HF cache / trace）
pkill -9 -f "vllm"                  # 强制清理异常崩溃残留的 GPU Worker
```

## 3. 自测

- [ ] `nvidia-smi topo -m` 里 `NV12`、`PIX`、`SYS` 分别代表什么互联层级？
- [ ] 进程无缘无故突然消失、日志没有 Python 报错栈，优先用哪条命令确认是不是 OOM Killer 干的？
