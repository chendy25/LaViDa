# LaViDa Attention Weights 保存功能说明

## 概述

本文档说明如何在 LaViDa 推理时保存 attention weights。

## 修改内容

### 1. 核心模型修改 (`modeling_llada.py`)

- **`_scaled_dot_product_attention`**: 添加 `output_attentions` 参数，支持手动计算并返回 attention weights
- **`attention`**: 修改方法签名，支持传递和返回 attention weights  
- **`LLaDASequentialBlock.forward`**: 传递 `output_attentions` 参数
- **`LLaDALlamaBlock.forward`**: 传递 `output_attentions` 参数
- **`LLaDABlockGroup.forward`**: 收集所有层的 attention weights
- **`LLaDAModel.forward`**: 添加 `output_attentions` 参数，收集并返回所有 attention weights
- **`LLaDAOutput`**: 添加 `attentions` 字段存储 attention weights
- **`LLaDAModelLM.forward`**: 移除 `output_attentions` 的 ValueError，支持传递该参数

### 2. 生成函数修改 (`generate.py`)

- 添加 `output_attentions` 参数：控制是否输出 attention weights
- 添加 `save_attention_dir` 参数：指定保存 attention weights 的目录
- 在每个推理 step 中：
  - 调用模型时传递 `output_attentions=True`
  - 收集所有层的 attention weights
  - 保存为 `.npz` 格式，文件名为 `step_0.npz`, `step_1.npz`, ..., `step_N.npz`

### 3. 推理脚本 (`predict_with_attention.py`)

创建了新的推理脚本，展示如何使用 attention weights 保存功能。

## 使用方法

### 基本用法

```python
import torch
from llava.model.builder import load_pretrained_model

# 加载模型
tokenizer, model, image_processor, max_length = load_pretrained_model(...)

# 推理时启用 attention weights 保存
output = model.generate(
    input_ids,
    images=image_tensor,
    image_sizes=image_sizes,
    output_attentions=True,  # 启用 attention weights 输出
    save_attention_dir='attentions',  # 指定保存目录
    max_new_tokens=64,
    block_length=64,
    step_ratio=0.5,  # 32 steps
    tokenizer=tokenizer,
    prefix_lm=True,
    verbose=True,
)
```

### 运行示例脚本

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa
python predict_with_attention.py
```

## 保存格式

### 文件结构

```
attentions/
├── step_0.npz
├── step_1.npz
├── step_2.npz
...
└── step_31.npz  (对于 32 steps)
```

### NPZ 文件内容

每个 `.npz` 文件包含所有 Transformer 层的 attention weights：

```python
import numpy as np

# 加载 attention weights
data = np.load('attentions/step_0.npz')

# 查看包含的层
print(list(data.keys()))  # ['layer_0', 'layer_1', ..., 'layer_N']

# 访问特定层的 attention weights
layer_0_attention = data['layer_0']  # shape: (batch_size, num_heads, seq_len, seq_len)
```

### Attention Weights 张量形状

- **形状**: `(batch_size, num_heads, seq_len, seq_len)`
- **含义**: `attention[b, h, i, j]` 表示在 batch `b` 中，第 `h` 个注意力头，位置 `i` 对位置 `j` 的注意力权重

## 示例：分析 Attention Weights

```python
import numpy as np
import matplotlib.pyplot as plt

# 加载某个 step 的 attention weights
step_data = np.load('attentions/step_5.npz')

# 选择某一层
layer_attention = step_data['layer_0']  # (1, num_heads, seq_len, seq_len)

# 可视化第一个 head 的 attention
head_0_attention = layer_attention[0, 0]  # (seq_len, seq_len)

plt.figure(figsize=(10, 8))
plt.imshow(head_0_attention, cmap='viridis', aspect='auto')
plt.colorbar()
plt.xlabel('Key Position')
plt.ylabel('Query Position')
plt.title('Attention Weights - Layer 0, Head 0, Step 5')
plt.savefig('attention_visualization.png')
plt.close()
```

## 注意事项

1. **内存消耗**: 保存 attention weights 会消耗额外的存储空间
   - 每个 step 的文件大小取决于：
     - 模型层数
     - 注意力头数
     - 序列长度
   - 建议在必要时才启用此功能

2. **性能影响**: 启用 `output_attentions=True` 会：
   - 禁用优化的 SDPA (Scaled Dot-Product Attention) 
   - 使用手动实现的 attention 计算
   - 可能导致推理速度略微降低

3. **Flash Attention 限制**: 
   - 使用 Flash Attention 时无法获取 attention weights
   - 此时返回的 attention weights 为 `None`

4. **文件管理**:
   - 每次运行会覆盖同名文件
   - 建议为不同的实验使用不同的保存目录

## 调试和验证

验证保存的 attention weights：

```python
import numpy as np
import os

attention_dir = 'attentions'
files = sorted([f for f in os.listdir(attention_dir) if f.endswith('.npz')])

print(f"总共保存了 {len(files)} 个文件")

for f in files[:3]:  # 检查前3个文件
    data = np.load(os.path.join(attention_dir, f))
    print(f"\n{f}:")
    for key in data.keys():
        print(f"  {key}: shape = {data[key].shape}, dtype = {data[key].dtype}")
        # 验证是否为有效的概率分布（每行和应该接近1）
        row_sums = data[key].sum(axis=-1)
        print(f"    行和范围: [{row_sums.min():.4f}, {row_sums.max():.4f}]")
```

## 常见问题

### Q: 为什么某些层没有 attention weights？

A: 在使用 activation checkpointing 或某些特定配置时，部分层的 attention weights 可能为 None。

### Q: 如何减少保存的文件大小？

A: 可以：
1. 只保存特定层的 attention weights（需要修改代码）
2. 使用更低的精度保存（如 float16）
3. 只保存部分 steps 的 attention weights

### Q: Attention weights 的数值范围是什么？

A: Attention weights 是经过 softmax 归一化的，每个位置的和为 1，范围在 [0, 1] 之间。

## 相关文件

- `llava/model/language_model/llada/modeling_llada.py`: 核心模型实现
- `llava/model/language_model/llada/generate.py`: 生成函数
- `predict_with_attention.py`: 示例推理脚本
- `ATTENTION_WEIGHTS_GUIDE.md`: 本文档

## 技术支持

如有问题或建议，请查看代码注释或联系开发团队。

