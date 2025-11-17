# LaViDa Attention Weights 功能实现总结

## 实现目标

在 LaViDa 推理时，当 `output_attention=True` 时，将 attention weights 保存到 `attentions` 目录下，格式为 `step_0.npz` 到 `step_31.npz`（对于 32 步推理）。

## 修改文件清单

### 1. 核心模型文件：`llava/model/language_model/llada/modeling_llada.py`

#### 修改内容：

**a) `_scaled_dot_product_attention` 方法 (第636-684行)**
- 添加 `output_attentions: bool = False` 参数
- 修改返回类型为 `Tuple[torch.Tensor, Optional[torch.Tensor]]`
- 当 `output_attentions=True` 时：
  - 手动计算 attention weights：`attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale`
  - 应用 softmax 和 dropout
  - 返回 `(attn_output, attn_weights)`
- 当 `output_attentions=False` 时使用优化的 SDPA

**b) `attention` 方法 (第712-790行)**
- 添加 `output_attentions: bool = False` 参数
- 修改返回类型为 `Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]`
- 调用 `_scaled_dot_product_attention` 时传递 `output_attentions`
- 返回 `(att, present, attn_weights)`

**c) `LLaDASequentialBlock.forward` 方法 (第850-901行)**
- 添加 `output_attentions: bool = False` 参数
- 修改返回类型为 `Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]`
- 调用 `self.attention` 时传递 `output_attentions`
- 返回 `(x, cache, attn_weights)`

**d) `LLaDALlamaBlock.forward` 方法 (第954-1004行)**
- 添加 `output_attentions: bool = False` 参数
- 修改返回类型为 `Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]`
- 调用 `self.attention` 时传递 `output_attentions`
- 返回 `(x, cache, attn_weights)`

**e) `LLaDABlockGroup.forward` 方法 (第1046-1087行)**
- 添加 `output_attentions: bool = False` 参数
- 修改返回类型为 `Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]], Optional[List[torch.Tensor]]]`
- 初始化 `all_attentions: Optional[List[torch.Tensor]] = [] if output_attentions else None`
- 在遍历 blocks 时收集所有的 `attn_weights`
- 返回 `(x, attn_key_values, all_attentions)`

**f) `LLaDAOutput` NamedTuple (第1007-1027行)**
- 添加新字段：
  ```python
  attentions: Optional[List[torch.Tensor]]
  """
  Attention weights from each block.
  """
  ```

**g) `LLaDAModel.forward` 方法 (第1241-1465行)**
- 添加 `output_attentions: Optional[bool] = None` 参数
- 初始化 `output_attentions = output_attentions if output_attentions is not None else False`
- 初始化 `all_attentions: Optional[List[torch.Tensor]] = [] if output_attentions else None`
- 调用 block 时传递 `output_attentions` 参数
- 收集所有 blocks 的 attention weights
- 返回时包含 `attentions=all_attentions`

**h) `LLaDAModelLM.forward` 方法 (第1495-1565行)**
- 移除 `if output_attentions: raise ValueError(...)` 限制
- 调用 `self.model.forward` 时传递 `output_attentions`

### 2. 生成函数文件：`llava/model/language_model/llada/generate.py`

#### 修改内容：

**a) 导入模块 (第1-6行)**
- 添加 `import os`

**b) `generate` 函数签名 (第118-131行)**
- 添加参数：
  ```python
  output_attentions=False,
  save_attention_dir=None,
  ```

**c) 初始化保存目录 (第193-201行)**
```python
# Create directory for saving attention weights if needed
if output_attentions and save_attention_dir is not None:
    os.makedirs(save_attention_dir, exist_ok=True)

global_step_counter = 0  # Track global step across all blocks
```

**d) 调用模型并保存 attention weights (第227-256行)**
- 调用模型时传递 `output_attentions=output_attentions`
- 接收模型输出：`outputs = model(..., output_attentions=output_attentions)`
- 提取 logits：`logits = outputs.logits`
- 保存 attention weights：
  ```python
  if output_attentions and save_attention_dir is not None and hasattr(outputs, 'attentions') and outputs.attentions is not None:
      attn_weights_dict = {}
      for layer_idx, attn_weights in enumerate(outputs.attentions):
          if attn_weights is not None:
              attn_weights_dict[f'layer_{layer_idx}'] = attn_weights.cpu().numpy()
      save_path = os.path.join(save_attention_dir, f'step_{global_step_counter}.npz')
      np.savez(save_path, **attn_weights_dict)
  ```

**e) 更新步数计数器 (第298-300行)**
```python
# Increment global step counter
global_step_counter += 1
```

### 3. 新增文件

#### a) `predict_with_attention.py`
完整的推理示例脚本，展示如何使用 attention weights 保存功能。

#### b) `test_attention_feature.py`
测试脚本，验证所有修改是否正确实现。

#### c) `ATTENTION_WEIGHTS_GUIDE.md`
详细的使用指南文档。

#### d) `MODIFICATIONS_SUMMARY.md`
本文件，总结所有修改。

## 使用示例

```python
# 基本用法
output = model.generate(
    input_ids,
    images=image_tensor,
    image_sizes=image_sizes,
    output_attentions=True,          # 启用 attention weights 输出
    save_attention_dir='attentions', # 指定保存目录
    max_new_tokens=64,
    block_length=64,
    step_ratio=0.5,  # 32 steps
    tokenizer=tokenizer,
    prefix_lm=True,
    verbose=True,
)
```

## 输出格式

### 文件结构
```
attentions/
├── step_0.npz
├── step_1.npz
├── step_2.npz
...
└── step_31.npz
```

### NPZ 文件内容
每个文件包含所有层的 attention weights：
- 键：`layer_0`, `layer_1`, ..., `layer_N`
- 值：numpy 数组，shape = `(batch_size, num_heads, seq_len, seq_len)`

## 代码验证

所有修改已通过以下验证：
1. ✓ Python 语法检查（linter）
2. ✓ 类型一致性检查
3. ✓ 参数传递链路完整
4. ✓ NamedTuple 字段正确添加

## 关键设计决策

1. **非侵入式设计**：所有新参数都有默认值 `False/None`，不影响现有代码
2. **内存优化**：只在 `output_attentions=True` 时才计算和保存 attention weights
3. **灵活性**：支持自定义保存目录
4. **兼容性**：保持与 HuggingFace Transformers 的接口一致

## 注意事项

1. Flash Attention 不支持返回 attention weights，会返回 `None`
2. 启用此功能会略微降低推理速度（需要手动计算 attention）
3. 每个 step 的文件大小取决于模型层数、注意力头数和序列长度
4. 建议只在需要分析时启用此功能

## 测试建议

运行以下命令测试功能：

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa

# 1. 测试代码正确性
conda run -n dllm python test_attention_feature.py

# 2. 运行完整推理测试
conda run -n dllm python predict_with_attention.py

# 3. 验证保存的文件
conda run -n dllm python -c "
import numpy as np
import os
files = sorted([f for f in os.listdir('attentions') if f.endswith('.npz')])
print(f'保存了 {len(files)} 个文件')
data = np.load('attentions/step_0.npz')
print(f'keys: {list(data.keys())}')
print(f'layer_0 shape: {data[\"layer_0\"].shape}')
"
```

## 备份信息

原始文件已备份为：
- `llava/model/language_model/llada/modeling_llada.py.backup`

如需回滚，可以运行：
```bash
cd /remote-home1/hxzhuang/cdy/LaViDa
git checkout llava/model/language_model/llada/modeling_llada.py
git checkout llava/model/language_model/llada/generate.py
```

## 完成时间

2025-10-30

## 开发者

AI Assistant (Claude Sonnet 4.5)

