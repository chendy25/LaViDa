# Gated Attention 权重部分加载说明

## 概述

本文档详细说明如何将预训练模型（不带 gated attention）的权重部分加载到带有 gated attention 的新模型中。

## 问题背景

### 为什么需要部分加载？

当我们在 LaViDa 模型中添加 gated attention 后，`att_proj` 层的输出维度会发生变化：

**原始模型（无 gating）**:
```
att_proj.weight: (d_model + 2*kv_dim, d_model)
                 (4128, 4096)
```

**Headwise Gated 模型**:
```
att_proj.weight: (d_model + 2*kv_dim + n_heads, d_model)
                 (4160, 4096)  # 增加了 32 个门控参数
```

**Elementwise Gated 模型**:
```
att_proj.weight: (d_model + 2*kv_dim + d_model, d_model)
                 (8224, 4096)  # 增加了 4096 个门控参数
```

这导致权重形状不匹配，无法直接使用 `load_state_dict(strict=True)`。

## 解决方案

### 方法 1: PyTorch 默认行为 (strict=False)

**特点**：简单，但不够精细

```python
model.load_state_dict(pretrained_state_dict, strict=False)
```

**结果**：
- ✅ 形状匹配的参数：成功加载
- ❌ 形状不匹配的参数：**完全跳过**，保持随机初始化
- ⚠️ 问题：`att_proj` 的 4128 维（原始部分）也没有加载，全部是随机值

### 方法 2: 手动部分加载（本项目采用）

**特点**：精细控制，最大化利用预训练权重

```python
# 对于 att_proj.weight
new_param.data[:old_out, :] = pretrained_param.data  # 复制原始部分
nn.init.normal_(new_param.data[old_out:, :], mean=0.0, std=0.02)  # 初始化门控部分
```

**结果**：
- ✅ 原始部分 (前 4128 维)：从预训练权重复制
- ✅ 门控部分 (后 32/4096 维)：使用 N(0, 0.02) 初始化
- 🎯 优点：最大化利用预训练知识，只有门控部分是新初始化的

## 实现细节

### 权重结构分析

以 Headwise Gating 为例，`att_proj` 的输出维度分配：

```python
# 原始模型 (4128 维)
[q (4096) | k (16) | v (16)]

# Headwise Gated 模型 (4160 维)
[q (4096) | k (16) | v (16) | gate (32)]
        ↑                           ↑
   复制自预训练              N(0, 0.02) 初始化
```

### 代码实现

```python
# att_proj.weight: (out_features, in_features)
new_out, new_in = new_param.shape  # (4160, 4096)
old_out, old_in = pretrained_param.shape  # (4128, 4096)

# 1. 复制原始部分 (前 4128 维)
new_param.data[:old_out, :] = pretrained_param.data

# 2. 初始化门控部分 (后 32 维)
gate_dim = new_out - old_out  # 32
nn.init.normal_(new_param.data[old_out:, :], mean=0.0, std=0.02)
```

### 偏置处理

```python
# att_proj.bias: (out_features,)
new_out = new_param.shape[0]  # 4160
old_out = pretrained_param.shape[0]  # 4128

# 1. 复制原始部分
new_param.data[:old_out] = pretrained_param.data

# 2. 初始化门控部分为 0 (与 PyTorch 默认偏置初始化一致)
nn.init.zeros_(new_param.data[old_out:])
```

## 初始化策略

### 为什么使用 N(0, 0.02)？

参考 `/remote-home1/hxzhuang/cdy/gated_attention` 中的 Qwen3 实现：

```python
# configuration_qwen3.py
initializer_range = 0.02

# modeling_qwen3.py
def _init_weights(self, module):
    std = self.config.initializer_range  # 0.02
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=std)
        if module.bias is not None:
            module.bias.data.zero_()
```

LaViDa 的 LLaDa 模型也使用相同的策略：

```python
# configuration_llada.py (第 354-360 行)
init_fn: InitFnType = InitFnType.normal
init_std: float = 0.02

# modeling_llada.py (第 91-174 行)
nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

### 门控初始值的影响

使用 N(0, 0.02) 初始化后，经过 sigmoid：

```python
gate_weight ~ N(0, 0.02)
gate_score = sigmoid(gate_weight) ≈ 0.5

# 初始时，门控值接近 0.5，既不过度抑制也不过度增强
attn_output = attn_output * sigmoid(gate_score)  # 初始约为 0.5 倍
```

这是一个合理的起点，模型可以在训练中学习调整。

## 使用方法

### 运行脚本

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa

# 运行带有部分权重加载的 gated attention 推理
python predict_with_gated_attention.py
```

### 脚本行为

1. **加载带 gated attention 的模型**
   ```python
   overwrite_config = {
       "headwise_attn_output_gate": True,
       "elementwise_attn_output_gate": False,
   }
   model = load_pretrained_model(..., overwrite_config=overwrite_config)
   ```

2. **加载预训练权重（不带 gating）**
   ```python
   pretrained_model = AutoModelForCausalLM.from_pretrained(pretrained)
   pretrained_state_dict = pretrained_model.state_dict()
   ```

3. **手动部分加载**
   ```python
   for name, param in model.state_dict().items():
       if 'att_proj' in name and 'weight' in name:
           # 复制原始部分 + 初始化门控部分
           param.data[:old_out, :] = pretrained_param.data
           nn.init.normal_(param.data[old_out:, :], mean=0.0, std=0.02)
   ```

### 输出示例

```
================================================================================
权重加载摘要
================================================================================
完全加载的参数: 245 个
部分加载的参数: 64 个  # 32 层 × 2 (weight + bias)
新初始化的参数: 0 个
跳过的参数: 0 个

部分加载的参数详情:
  • model.transformer.blocks.0.att_proj.weight
    - 形状: [4160, 4096]
    - 门控维度大小: 32
  • model.transformer.blocks.0.att_proj.bias
    - 形状: [4160]
    - 门控维度大小: 32
  ...
  (32 层，共 64 个参数)
```

## 与 Qwen3 Gated Attention 的对比

| 方面 | Qwen3 | LaViDa |
|------|-------|--------|
| **模型架构** | Decoder-only Transformer | Masked Diffusion + Transformer |
| **Gating 位置** | `q_proj` 输出 | `att_proj` 输出 |
| **Headwise 维度** | `d_model + n_heads` | `d_model + 2*kv_dim + n_heads` |
| **Elementwise 维度** | `d_model * 2` | `d_model + 2*kv_dim + d_model` |
| **初始化策略** | N(0, 0.02) | N(0, 0.02) ✅ 一致 |
| **偏置初始化** | 0 | 0 ✅ 一致 |

## 验证方法

### 1. 检查参数形状

```python
first_block = model.model.transformer.blocks[0]
out_features = first_block.att_proj.out_features
print(f"att_proj.out_features: {out_features}")
# Headwise: 4160 (4128 + 32)
# Elementwise: 8224 (4128 + 4096)
```

### 2. 检查加载统计

```python
print(f"部分加载的参数: {len(stats['partially_loaded'])} 个")
# 应该是 64 个 (32 层 × 2)
```

### 3. 对比推理结果

运行推理并与原始模型对比：
- 原始模型输出应该是高质量的
- Gated 模型初始可能略差（因为门控部分是新的）
- 经过微调后应该能达到或超过原始模型

## 注意事项

### ⚠️ 重要警告

1. **初始性能可能下降**：由于门控参数是随机初始化的，直接使用可能导致性能下降。

2. **建议微调**：在目标数据集上进行微调，让模型学习合适的门控值。

3. **门控值范围**：初始时 `sigmoid(gate_score) ≈ 0.5`，训练后会自动调整。

### 💡 最佳实践

1. **快速测试**：使用部分加载的权重直接推理
2. **研究使用**：分析门控值的分布和变化
3. **生产使用**：在数据集上微调后再部署

## 总结

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **strict=False** | 简单 | 浪费预训练权重 | 不推荐 |
| **部分加载** | 最大化利用预训练 | 需要手动实现 | ✅ 推荐 |
| **从头训练** | 完全可控 | 成本高 | 有充足资源时 |

**本项目采用"部分加载"方法**，在保留预训练知识的同时，为 gated attention 添加合理的初始化。

## 参考文献

1. [Gated Attention for Large Language Models (NeurIPS 2025 Oral)](https://arxiv.org/abs/2505.06708)
2. [Qwen3 Gated Attention Implementation](https://github.com/QwenLM/Qwen3)
3. [LaViDa: Large Diffusion Language Model (NeurIPS 2025 Spotlight)](https://arxiv.org/abs/2505.16839)


