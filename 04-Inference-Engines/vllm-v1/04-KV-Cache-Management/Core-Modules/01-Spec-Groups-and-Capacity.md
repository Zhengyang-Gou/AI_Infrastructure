---
module: 04-Inference-Engines
submodule: vllm-v1
topic: 04-KV-Cache-Management
done: true
---

# 01 · 规格、分组与容量

## 1. 核心问题与设计动机

不同模型架构的 KV 形态差异很大：GQA/MQA、K/V 不等宽（如 MLA）、FP8/FP4 KV 量化，乃至同时包含全注意力与滑窗注意力的混合模型。如果块池把“每层每块占多少字节”和“总共有多少可借块”写死成固定公式，每支持一种新架构都要大改调度与显存分配逻辑。

vLLM 通过 `KVCacheSpec → KVCacheGroupSpec → KVCacheConfig` 三层抽象将规格与容量解耦：各层上报自身 page 字节成本，兼容层聚合成同一分组共用一套逻辑块表，再按可用字节预算一次性折算出块池容量。本篇以各层 `KVCacheSpec` 与字节预算为输入，止于产出 `KVCacheConfig`；显存探测与物理张量分配归 05。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [kv_cache_interface.py](../../../../repos/vllm/vllm/v1/kv_cache_interface.py) | `FullAttentionSpec`、`KVCacheTensor`、`KVCacheGroupSpec`、`KVCacheConfig` | 描述单层 page 字节数、层分组与总存储规划 |
| [kv_cache_utils.py](../../../../repos/vllm/vllm/v1/core/kv_cache_utils.py) | `get_kv_cache_groups`、`get_kv_cache_config_from_groups`、`get_num_blocks` | 合并兼容层分组、按预算计算 `num_blocks` 与生成配置 |

| 关键字段 | 含义 |
| --- | --- |
| `block_size` | 单个缓存块覆盖的 token 数（主线默认 16） |
| `page_size_bytes` | **单层、单个缓存块**占用的字节数（含量化 scale 或对齐成本） |
| `num_blocks` | 共享块池的原始物理块 ID 容量（含 1 个保留的 `null_block`） |
| `kv_cache_tensors` | 每段待分配存储的 `size` 与 `shared_by` 层名列表（仅描述，尚未分配 GPU 显存） |

## 3. 主干机制与关键代码

### 3.1 `real_page_size_bytes` 将架构与量化差异统一收敛为单层每块字节数

`FullAttentionSpec` 允许 K/V 维度不同（`head_size` 与 `head_size_v`），并针对 NVFP4、INT4 等量化模式把 packed 数据与 scale 成本直接计入 `last_dim`：

```python
# 文件：vllm/v1/kv_cache_interface.py
# 类：FullAttentionSpec
# 函数：real_page_size_bytes
# 源码范围：L335–L350（连续节选）
@property
def real_page_size_bytes(self) -> int:
    if self.kv_quant_mode.is_nvfp4:
        # Packed layout per head: fp4 data + fp8 block scales.
        # fp4 data: head_size//2 bytes (2 fp4 values per byte)
        # fp8 block scale: head_size//16 bytes (1 scale per 16 elements)
        last_dim = nvfp4_kv_cache_full_dim(
            self.head_size
        ) + nvfp4_kv_cache_full_dim(self.head_size_v)
    elif self.kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        last_dim = self.head_size // 2 + self.head_size_v // 2
    else:
        last_dim = self.head_size + self.head_size_v
    return (
        self.block_size * self.num_kv_heads * last_dim * get_dtype_size(self.dtype)
    )
```

在普通 K/V 等宽、无量化场景下，每层每块成本简化为 `2 × block_size × num_kv_heads × head_size × dtype字节数`。

### 3.2 兼容层聚合成组，一个池中块 ID 横跨组内全部层

`get_kv_cache_groups()` 将规格兼容的层归入同一个 `KVCacheGroupSpec`（普通纯全注意力模型全部 32 层落入单组）。`get_num_blocks()` 按“每层 page 大小 × 组内层数”整除可用字节预算，支持用 `num_gpu_blocks_override` 覆写，最后由 `get_kv_cache_config_from_groups()` 封装为 `KVCacheConfig`：

```python
# 文件：vllm/v1/core/kv_cache_utils.py
# 类：无（模块级函数）
# 函数：get_num_blocks
# 源码范围：L1008–L1010（连续节选）
num_blocks = int(available_memory // page_size // num_layers)
num_blocks = max(num_blocks, 0)
return may_override_num_blocks(vllm_config, num_blocks)
```

```python
# 文件：vllm/v1/core/kv_cache_utils.py
# 类：无（模块级函数）
# 函数：get_kv_cache_config_from_groups
# 源码范围：L1439–L1443（连续节选）
return KVCacheConfig(
    num_blocks=num_blocks,
    kv_cache_tensors=kv_cache_tensors,
    kv_cache_groups=kv_cache_groups,
)
```

## 4. 避坑点与容量算例（32 层 / 16 GiB）

假设外部交来的 KV 可用预算为 **16 GiB**，模型 32 层、8 个 KV heads、`head_size=128`、FP16、`block_size=16`：

| 项目 | 计算 | 结果 |
| --- | --- | ---: |
| 每层每块（page） | `2 × 16 × 8 × 128 × 2` | `64 KiB` |
| 一个池块 ID 覆盖 32 层 | `32 × 64 KiB` | `2 MiB` |
| 原始块池容量 `num_blocks` | `16 GiB / 2 MiB` | `8192` 块 |
| 扣除 `null_block` 后可借块 | `8192 - 1` | `8191` 块 |
| 理论最大并发 token 槽 | `8191 × 16` | `131,056` |

**容易误解的点：**
- **缓存分组 ≠ 跨层共享相同 K/V 数值**：同组各层各自持有独立的物理存储，只是共用同一份逻辑块到物理块 ID 的索引表；请求块数不应再乘以层数。
- **`num_blocks` ≠ 普通请求最大可借块数**：`BlockPool` 初始化会摘出 `block_id=0` 作为 `null_block` 占位，实际可借块为 `num_blocks - 1`。
- **`real_page_size_bytes` 只算容量，不代表物理张量维度顺序**：Attention 后端实际的 K/V 物理张量分配与维度排列由 [05 · Model and Weight Loading](../../05-Model-and-Weight-Loading/README.md) 与具体 Attention 后端决定。
- **多分组共享池时 `num_layers` 不是全模型层数**：调用处传入的是组大小 `group_size`，混合架构不能直接套用单组简式。

## 5. 性能视角与自测

- **GQA 与 KV 量化的容量乘数效应**：从公式直接可见，KV 容量与 `num_kv_heads × dtype_size` 成反比。将 MHA（32 KV heads）换成 GQA（8 KV heads）直接让可并发 token 槽暴涨 4×；再叠加 FP8 KV Cache，显存吞吐与最大并发 batch 再翻 2×，直接推高 Decode 吞吐上限。
- **层分组将块表元数据开销压缩 $L$ 倍**：全模型 32～80 层只需维护一套块表和一次前缀查找，使每步 `schedule()` 与 `BlockTable` H2D 搬运开销与模型深度解耦。
- **配置与分配分离支持多卡对齐**：先在所有 Worker 测出可用字节并交回统一协调（`get_kv_cache_configs` 取最小公共块数），再下发同一份 `KVCacheConfig` 分配张量，避免多卡因显存微小偏差导致块 ID 不一致。

**自测思考：**
1. 为什么 `real_page_size_bytes` 使用 `num_kv_heads` 而不是 query heads，GQA 模型相比同参数量 MHA 模型对并发吞吐的收益从公式里如何体现？
2. 为什么 32 层模型在单组下块池容量是 `8192`（每块对应 2 MiB），而不是把 32 层拆开变成 `8192 × 32` 个独立块？
3. 如果将 `block_size` 从 16 扩大到 64，对块表长度、尾块内部碎片和前缀缓存命中粒度分别有什么影响？

> [!note]- 参考答案
>
> 1. **KV Cache 只存储 Key 和 Value 投影，不存储 Query**：从公式 `block_size × num_kv_heads × (head_size + head_size_v) × dtype_size` 可见，每块字节成本与 `num_kv_heads` 成正比。相比 32 KV heads 的 MHA，采用 8 KV heads 的 GQA 直接将单块显存缩为 1/4，同等显存下可并发的 KV 槽数扩大 4×，同时 Decode 阶段读取 KV 的 HBM 带宽开销也降为 1/4，大幅推高最大并发与吞吐上限。
>
> 2. **用单套逻辑块表统一映射组内全部 32 层，极大压缩元数据与查找成本**：同组 32 层的注意力结构与生命周期完全一致，它们在每个逻辑位置总是同时分配、同时命中、同时释放。把 32 层合为 1 个共享池块 ID（对应各层同一槽位），让请求块表长度、前缀哈希查找和每步 `BlockTable` H2D 拷贝开销直接缩减 32 倍。
>
> 3. **块表变短，但内部碎片与前缀重算成本均上升**：`block_size` 从 16 扩大到 64 后，同长度序列的块表长度缩为 1/4（减少 Attention 索引间接寻址），但平均每条请求的尾块内部浪费从 8 token 增至 32 token；同时前缀缓存必须按 64 token 整块对齐命中，遇到微小差异或 `num_tokens - 1` 边界截断时最多会多浪费 63 个 token 的重算。

[章节目录](../README.md) · [本章概览](../Overview.md) · [下一篇：块池与引用计数](02-Block-Pool-and-References.md)
