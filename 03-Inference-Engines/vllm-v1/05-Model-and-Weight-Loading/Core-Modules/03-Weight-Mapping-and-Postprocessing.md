---
module: 03-Inference-Engines
submodule: vllm-v1
topic: 05-Model-and-Weight-Loading
done: false
---

# 03 · 权重映射与后处理

## 1. 核心问题与设计动机

Hugging Face Checkpoint 为了训练通用性，通常把 `q_proj`、`k_proj`、`v_proj` 存成三个独立张量，把 FFN 的 `gate_proj`、`up_proj` 存成两个独立张量。但在推理时，如果按原样分别执行 3 次和 2 次小矩阵乘，不仅多出大量 CUDA Kernel Launch 开销，还迫使同一份输入激活反复从 HBM 读取多遍。

vLLM 在模型定义中将其合并为 `qkv_proj` 和 `gate_up_proj`，并在装载期通过 `WeightsMapper` + `AutoWeightsLoader` 把分散的源张量精准写入融合参数的对应区域，随后经 `process_weights_after_loading()` 一次性完成量化/算子所需的离线格式重排。本篇以本地 `Qwen2Model` 为例，止于参数写入与后处理完成；TP 跨卡切分归 10。

## 2. 核心数据结构与源码入口

| 文件 | 类 / 函数 | 职责 |
| --- | --- | --- |
| [models/qwen2.py](../../../../repos/vllm/vllm/model_executor/models/qwen2.py) | `Qwen2Model.hf_to_vllm_mapper`、`load_weights` | 声明 QKV/GateUp 融合映射并交给通用加载器 |
| [models/utils.py](../../../../repos/vllm/vllm/model_executor/models/utils.py) | `WeightsMapper`、`AutoWeightsLoader` | 改写参数名、附加 `shard_id` 并按模块树递归路由 |
| [layers/linear.py](../../../../repos/vllm/vllm/model_executor/layers/linear.py) | `QKVParallelLinear.load_weights` | 读取 `shard_id` 并调用专用 `param.weight_loader` |
| [model_loader/weight_utils.py](../../../../repos/vllm/vllm/model_executor/model_loader/weight_utils.py) | `default_weight_loader` | 普通单参数的严格形状检查与 `copy_` 写入 |
| [model_loader/utils.py](../../../../repos/vllm/vllm/model_executor/model_loader/utils.py) | `process_weights_after_loading` | 装载后遍历模块触发量化/Attention 离线重排 hook |

## 3. 主干机制与关键代码

### 3.1 `WeightsMapper` 改写目标路径，并把融合片段身份 `shard_id` 附着在张量上

`Qwen2Model` 只需声明 `orig_to_new_stacked` 映射表并交给 `AutoWeightsLoader`；`WeightsMapper.apply()` 在流式遍历时重命名路径，并将 `shard_id`（`"q"`/`"k"`/`"v"` 或 `0`/`1`）动态挂到 `data.shard_id` 上随张量向下游传递：

```python
# 文件：vllm/model_executor/models/qwen2.py
# 类：Qwen2Model
# 函数：无（类属性 hf_to_vllm_mapper）
# 源码范围：L323–L332（连续节选）
hf_to_vllm_mapper = WeightsMapper(
    orig_to_new_stacked={
        # weight_name: (param_name, shard_id)
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }
)
```

```python
# 文件：vllm/model_executor/models/utils.py
# 类：WeightsMapper
# 函数：apply
# 源码范围：L137–L147（连续节选）
def apply(
    self, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    for name, data in weights:
        result = self._map_name_with_shard(name)
        if result is None:
            continue
        out_name, shard_id = result
        if shard_id is not None:
            data.shard_id = shard_id
        yield out_name, data
```

### 3.2 模块级路由与参数级 `weight_loader` 分层协作，严查形状防静默错位

`AutoWeightsLoader` 沿模块树下钻：遇到 `QKVParallelLinear` 等复合层走其专用 `load_weights()`（按 `shard_id` 计算偏移写入融合大张量的局部切片）；普通参数则回退到 `_load_param()` → `default_weight_loader()`，严格断言 `param.size() == loaded_weight.size()` 后执行原地 `copy_`：

```python
# 文件：vllm/model_executor/models/utils.py
# 类：AutoWeightsLoader
# 函数：_load_param
# 源码范围：L280–L285（连续节选）
weight_loader = getattr(param, "weight_loader", default_weight_loader)
weight_loader(param, weight_data)

logger.debug("Loaded weight %s with shape %s", weight_qualname, param.shape)

yield weight_qualname
```

```python
# 文件：vllm/model_executor/model_loader/weight_utils.py
# 类：无（模块级函数）
# 函数：default_weight_loader
# 源码范围：L1231–L1249（连续节选）
def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    try:
        if param.numel() == 1 and loaded_weight.numel() == 1:
            # Sometimes scalar values aren't considered tensors with shapes
            # so if both param and loaded_weight are a scalar,
            # reshape to match before copying
            param.data.copy_(loaded_weight.view(param.shape))
        else:
            assert param.size() == loaded_weight.size(), (
                f"Attempted to load weight ({loaded_weight.size()}) "
                f"into parameter ({param.size()})"
            )

            param.data.copy_(loaded_weight)
    except Exception:
        # NOTE: This exception is added for the purpose of setting breakpoint to
        # debug weight loading issues.
        raise
```

### 3.3 `process_weights_after_loading` 在交付前一次性完成离线格式重排

权重全部 `copy_` 完毕后，`BaseModelLoader` 调用 `process_weights_after_loading()` 遍历所有子模块，触发各层 `quant_method`（如 Marlin W4A16 权重交错打包、FP8 scale 预处理、cuBLASLt 转置布局）及 Attention/模型级后处理 hook，使权重直接处于对应 GPU Kernel 的最优访存形态。

## 4. 避坑点与一条 `q_proj` 的装载路径

```text
checkpoint：model.layers.0.self_attn.q_proj.weight
  → AutoWeightsLoader 进入 model 子模块
  → Qwen2Model.hf_to_vllm_mapper：重命名为 .qkv_proj.weight，并附加 data.shard_id = "q"
  → 模块树路由至 layers.0.self_attn.qkv_proj（QKVParallelLinear）
  → 调用 param.weight_loader(param, data, "q")，精准写入融合大张量的 Q 切片区域
```

**容易误解的点：**
- **`shard_id` ≠ TP rank**：`"q"`/`"k"`/`"v"` 标识融合张量内部的逻辑投影分片，在单卡 `TP=1` 下同样生效；多卡并行切分由参数加载器在切片内再按 rank 截取。
- **普通回退 `default_weight_loader` 不能替代融合加载器**：绕过 `QKVParallelLinear` 直接把单个 `q_proj` 拷给 `qkv_proj` 会直接触发形状断言失败。
- **权重拷贝完 ≠ 可以直接前向**：非量化路径下某些后端或 Attention 层也可能依赖 `process_weights_after_loading` 完成布局准备或视图初始化，不能省略。
- **缺失权重并非一律报错或一律跳过**：如 tied embedding 共享 `embed_tokens` 与 `lm_head` 时，跳过规则必须由模型显式声明。

## 5. 性能视角与自测

- **QKV 与 Gate+Up 融合是 Decode 阶段最直接的算子提速手段**：Decode 阶段 `batch_size` 较小、受 HBM 显存带宽主导；把 3 次 Q/K/V 线性投影合并为 1 次 `qkv_proj` GEMM，把 Gate+Up 合并为 1 次 `gate_up_proj` GEMM，不仅将每层线性 Kernel Launch 从 7 次压到 4 次（32 层立省近百次 Launch），更让同一输入隐藏状态只需从 HBM 读取 1 遍，同时增大矩阵维度 $N$ 显著提高 Tensor Core 利用率。
- **启动期离线重排（`process_weights_after_loading`）换取运行期零布局成本**：高性能量化 Kernel（如 Marlin W4A16、Cutlass FP8）对权重的内存排布有严格硬件对齐要求；在装载期一次性重排完，此后成千上万轮 Decode 前向零转换开销。
- **严格形状断言是低成本正确性防线**：在 `copy_` 前校验尺寸而不是静默 `reshape`，能在新模型适配或 GQA 头数配置错配时第一时间暴露问题，避免模型吐出隐蔽乱码。

**自测思考：**
1. 从 GPU 访存带宽和 Kernel Launch 两个维度解释：为什么 vLLM 要费劲在加载时把 `q_proj`/`k_proj`/`v_proj` 融合成一个 `qkv_proj`？
2. `q`/`k`/`v` 的 `shard_id` 和 Tensor Parallel 的 `tp_rank` 分别解决什么维度的问题？
3. 为什么量化权重的布局重排（如 Marlin 格式转换）必须放在 `process_weights_after_loading()` 里，而不是在每次前向计算时动态做？

> [!note]- 参考答案
>
> 1. **减少 2/3 Kernel Launch 并把同一份输入激活的 HBM 读取从 3 遍降为 1 遍**：Decode 阶段单步 `batch_size` 较小、极度受 HBM 带宽与 CPU 下发延迟制约。将 3 次独立小矩阵乘合并成 1 次 `qkv_proj` GEMM，不仅每层立省 2 次 Kernel Launch（32 层即省 64 次），而且共享输入 `hidden_states` 只需从 HBM 读入片上 SRAM 一次即可同时算出 Q/K/V，更大的输出维度 $N$ 也能更充分地填满 GPU SM 与 Tensor Core。
>
> 2. **逻辑投影分区 vs 跨卡物理切分**：`shard_id`（`"q"`/`"k"`/`"v"`）解决的是“单份融合大参数内部，这段源张量应写入 Q、K 还是 V 哪一段逻辑切片”，在单卡 `TP=1` 下同样必需；`tp_rank` 解决的是“多卡张量并行时，每张卡各自只截取该逻辑切片中的哪一部分列/行”。两者正交叠加。
>
> 3. **一次启动重排换取线上数百万步前向零开销**：Marlin W4A16、Cutlass FP8 等高性能算子要求权重按特定 warp tile 交错排布或预先合并 scale，布局重排本身需要全量读写权重显存，代价极高。放在 `process_weights_after_loading()` 中一次性离线完成，后续运行期每一轮 Decode 都能直接以最优内存 coalescing 形态上 Tensor Core 计算。

[章节目录](../README.md) · [上一篇：权重文件与加载流程](02-Weight-Files-and-Loading.md) · [下一篇：显存探测与 KV 张量初始化](04-Memory-Profiling-and-KV-Initialization.md)
