# Gated Attention 功能实现说明

## 目录

1. [功能概述](#功能概述)
2. [使用方法](#使用方法)
3. [参数加载机制详解](#参数加载机制详解)
4. [新增参数初始化](#新增参数初始化)
5. [测试和验证](#测试和验证)
6. [注意事项](#注意事项)

---

## 功能概述

本项目在 LaViDa 基础上实现了两种 Gated Attention 机制：

### 1. Headwise Gated Attention (按头门控)

**原理**: 每个注意力头有独立的门控标量，用于调节该头的输出重要性。

**实现**:
- Query 投影层额外输出 `n_heads` 个门控值
- 门控应用: `att = att * sigmoid(gate_score)`
- 门控值形状: `(batch_size, seq_len, n_heads, 1)`

**代码位置**: `modeling_llada.py` 第 886-898 行

```python
# 从 q_proj 输出中提取 query 和 gate_score
q_out: [batch_size, seq_len, d_model + n_heads]
q, gate_score = split(q_out)

# 应用门控
att = att * sigmoid(gate_score)  # (B, L, n_heads, head_dim)
```

### 2. Elementwise Gated Attention (按元素门控)

**原理**: 注意力输出的每个元素都有独立的门控值，提供最细粒度的控制。

**实现**:
- Query 投影层额外输出 `d_model` 个门控值
- 门控应用: `att = att * sigmoid(gate_score)`
- 门控值形状: `(batch_size, seq_len, n_heads, head_dim)`

**代码位置**: `modeling_llada.py` 第 899-911 行

```python
# 从 q_proj 输出中提取 query 和 gate_score
q_out: [batch_size, seq_len, d_model * 2]
q, gate_score = split(q_out)

# 应用门控
att = att * sigmoid(gate_score)  # (B, L, n_heads, head_dim)
```

---

## 使用方法

### 1. 基本推理（启用 Headwise Gating）

```python
from llava.model.builder import load_pretrained_model

# 配置 gating 模式
overwrite_config = {
    "headwise_attn_output_gate": True,
    "elementwise_attn_output_gate": False,
}

# 加载模型
tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained="jacklishufan/lavida-llada-v1.0-instruct",
    model_name="llava_llada",
    device_map="cuda:0",
    torch_dtype='bfloat16',
    overwrite_config=overwrite_config
)

# 推理
output = model.generate(
    input_ids,
    images=image_tensor,
    image_sizes=image_sizes,
    max_new_tokens=64,
    tokenizer=tokenizer,
    # ... 其他参数
)
```

### 2. 使用提供的推理脚本

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa

# 运行 gated attention 推理
python predict_with_gated_attention.py
```

脚本中可以修改 `gating_mode` 变量来选择不同模式：
- `"headwise"`: Headwise Gating
- `"elementwise"`: Elementwise Gating
- `"none"`: 不启用 gating

### 3. 配置选项对比

| 配置 | headwise_attn_output_gate | elementwise_attn_output_gate | 额外参数（每层） |
|------|--------------------------|----------------------------|----------------|
| 原始模型 | False | False | 0 |
| Headwise | True | False | n_heads 个 |
| Elementwise | False | True | d_model 个 |

---

## 参数加载机制详解

### 问题：预训练权重和新模型参数形状不匹配

当启用 gated attention 时，投影层的输出维度会改变：

| 模型类型 | att_proj 输出维度 | 示例（d_model=4096, n_heads=32） |
|---------|------------------|--------------------------------|
| 原始 | q + k + v | 4096 + 2×512 = 5120 |
| Headwise | (q+gate) + k + v | 4128 + 2×512 = 5152 |
| Elementwise | (q+gate) + k + v | 8192 + 2×512 = 9216 |

### 解决方案：PyTorch 的 strict=False 机制

#### 1. 加载流程

```python
# 在 builder.py 中
model = LlavaLladaForMaskedDiffusion.from_pretrained(
    model_path, 
    low_cpu_mem_usage=True,
    **kwargs
)
```

内部流程：
```
1. 根据 config 创建新模型
   ├─ 包含 gated attention 的额外参数
   └─ 所有参数随机初始化 N(0, 0.02)

2. 下载预训练权重 state_dict

3. 调用 load_state_dict(state_dict, strict=False)
   ├─ strict=False 允许部分加载
   ├─ 遇到形状不匹配的参数时跳过
   └─ 不匹配的参数保持随机初始化

4. 返回加载后的模型
   ├─ 大部分参数: 从预训练权重加载 ✓
   └─ att_proj/q_proj: 保持随机初始化 (形状改变)
```

#### 2. 参数匹配规则

```python
# PyTorch 内部逻辑（简化）
for name, param in state_dict.items():
    if name in model.state_dict():
        model_param = model.state_dict()[name]
        
        if param.shape == model_param.shape:
            # 形状匹配，加载权重
            model_param.copy_(param)
        else:
            # 形状不匹配，跳过
            # 参数保持初始化状态
            missing_keys.append(name)
    else:
        unexpected_keys.append(name)
```

#### 3. 实际示例

```python
# 预训练权重
state_dict['blocks.0.att_proj.weight'].shape
# torch.Size([5120, 4096])  # (out, in)

# 新模型 (headwise gating)
model.blocks[0].att_proj.weight.shape
# torch.Size([5152, 4096])  # 多了 32 维

# 结果
# ❌ 形状不匹配 (5120 != 5152)
# ⚠️  跳过加载，保持随机初始化
```

---

## 新增参数初始化

### 1. 初始化策略

所有新增的门控参数使用与原模型相同的初始化策略：

```python
# configuration_llada.py
init_fn: InitFnType = InitFnType.normal  # 正态分布
init_std: float = 0.02                   # 标准差
```

### 2. 初始化代码

在 `modeling_llada.py` 中：

```python
# LLaDASequentialBlock.__init__
self.att_proj = nn.Linear(
    config.d_model, 
    sum(self.fused_dims),  # 包含门控参数的输出维度
    bias=config.include_bias | config.include_qkv_bias,
    device=config.init_device
)

# reset_parameters()
init_weights(
    self.config, 
    self.att_proj,
    d=self.config.d_model,
    layer_id=None,
    type_of_module=ModuleType.in_module
)
```

### 3. init_weights 函数

```python
def init_weights(config, module, ...):
    if config.init_fn == InitFnType.normal:
        std = config.init_std  # 0.02
        nn.init.normal_(module.weight, mean=0.0, std=std)
        # 门控参数初始化为 N(0, 0.02)
```

### 4. 初始化值的含义

```python
# 门控参数初始化为 N(0, 0.02)
gate_weight ~ N(0, 0.02)

# 经过 sigmoid 后
sigmoid(N(0, 0.02)) ≈ 0.5

# 所以初始时门控值接近 0.5
# 不会过度抑制或增强注意力输出
```

---

## 测试和验证

### 1. 运行测试脚本

```bash
# 测试参数加载机制（小模型）
python test_gated_attention_loading.py

# 测试完整推理（需要 GPU）
python predict_with_gated_attention.py
```

### 2. 验证参数形状

`predict_with_gated_attention.py` 会自动验证：

```python
# 输出示例
模型配置:
  - headwise_attn_output_gate: True
  - elementwise_attn_output_gate: False
  - n_heads: 32
  - d_model: 4096

验证模型参数形状:
  - Block 0 att_proj: in=4096, out=5152
    期望输出维度 (with headwise gating): 5152
    实际输出维度: 5152
    形状匹配: True
```

### 3. 检查参数统计

```python
# 检查某一层的参数
first_block = model.model.transformer.blocks[0]
weight = first_block.att_proj.weight

print(f"mean: {weight.mean().item():.6f}")
print(f"std: {weight.std().item():.6f}")

# 如果是随机初始化: mean ≈ 0, std ≈ 0.02
# 如果是加载的权重: std 会更大
```

### 4. 查看加载日志

```python
import logging
logging.basicConfig(level=logging.INFO)

# 加载模型时会打印
model = load_pretrained_model(...)

# 日志输出:
# - Some weights were not initialized from checkpoint
# - missing_keys: ['blocks.0.att_proj.weight', ...]
```

---

## 注意事项

### 1. 性能影响

⚠️ **直接使用会导致性能下降**

原因：
- `att_proj`/`q_proj` 层的权重是随机初始化的
- 没有经过预训练

解决方案：
- **方案 A**: 手动复制部分权重（见下文）
- **方案 B**: 在少量数据上微调
- **方案 C**: 完整重新训练

### 2. 手动复制权重（推荐用于快速测试）

```python
import torch

# 加载预训练权重
pretrained_dict = torch.load('checkpoint.bin')
model_dict = model.state_dict()

# 手动处理 att_proj.weight
for name in pretrained_dict:
    if 'att_proj.weight' in name or 'q_proj.weight' in name:
        pretrained_param = pretrained_dict[name]
        model_param = model_dict[name]
        
        if model_param.shape[0] > pretrained_param.shape[0]:
            # 复制原始部分
            out_dim_old = pretrained_param.shape[0]
            model_param[:out_dim_old, :] = pretrained_param
            
            # 新增部分保持随机初始化（门控参数）
            print(f"{name}: 复制前 {out_dim_old} 维，保留新增部分")

# 加载修改后的权重
model.load_state_dict(model_dict)
```

### 3. 微调建议

```python
# 冻结大部分参数，只训练门控相关层
for name, param in model.named_parameters():
    if 'att_proj' not in name and 'q_proj' not in name:
        param.requires_grad = False
    else:
        param.requires_grad = True

# 使用小学习率微调
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-5
)
```

### 4. 内存和计算开销

| 模型类型 | 额外参数（每层） | 额外计算 |
|---------|----------------|---------|
| Headwise | ~0.001% | 可忽略 |
| Elementwise | ~10% | 小幅增加 |

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `predict_with_gated_attention.py` | 完整的推理脚本 |
| `test_gated_attention_loading.py` | 参数加载机制测试 |
| `GATED_ATTENTION_PARAMETER_LOADING.md` | 参数加载详细文档 |
| `GATED_ATTENTION_README.md` | 本文档 |

## 相关代码位置

| 功能 | 文件 | 行号 |
|------|------|------|
| Gating 配置 | `configuration_llada.py` | 284-294 |
| Headwise 实现 | `modeling_llada.py` | 886-898 |
| Elementwise 实现 | `modeling_llada.py` | 899-911 |
| 门控应用 | `modeling_llada.py` | 924-930 |
| 参数初始化 | `modeling_llada.py` | 91-174 |
| 模型加载 | `builder.py` | 182-184 |

---

## 常见问题

### Q1: 为什么启用 gating 后性能下降？

A: 因为相关层的参数是随机初始化的，没有从预训练权重加载。需要微调或手动复制权重。

### Q2: 如何知道参数是否被正确加载？

A: 查看加载日志中的 `missing_keys`，或检查参数的统计信息（mean 和 std）。

### Q3: Headwise 和 Elementwise 哪个更好？

A: 
- **Headwise**: 参数少，计算快，适合快速实验
- **Elementwise**: 表达能力强，但参数多，需要更多数据

### Q4: 可以同时启用两种 gating 吗？

A: 不可以，配置中只能选择一种。

### Q5: 如何从头训练 gated attention 模型？

A: 修改训练脚本的配置，添加：
```python
overwrite_config = {
    "headwise_attn_output_gate": True,
    "elementwise_attn_output_gate": False,
}
```

---

## 总结

1. ✅ **实现了两种 gated attention 机制**
   - Headwise: 每个 head 一个门控标量
   - Elementwise: 每个元素独立门控

2. ✅ **参数加载机制清晰**
   - 使用 `strict=False` 允许部分加载
   - 形状不匹配的参数保持随机初始化

3. ✅ **新增参数初始化合理**
   - 使用标准的正态分布 N(0, 0.02)
   - 符合 Transformer 最佳实践

4. ⚠️ **需要注意的问题**
   - 直接使用性能会下降
   - 需要微调或手动处理权重
   - 建议先在小数据集上验证

5. 📚 **提供了完整的文档和测试工具**
   - 推理脚本
   - 测试脚本
   - 详细文档



