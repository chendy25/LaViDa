"""
测试脚本：演示 Gated Attention 参数加载和初始化机制

这个脚本会：
1. 加载原始模型（无 gating）
2. 加载启用 gating 的模型
3. 对比参数形状和统计信息
4. 验证参数匹配机制
"""

import torch
import numpy as np
from llava.model.language_model.llada.configuration_llada import LLaDAConfig, ModelConfig
from llava.model.language_model.llada.modeling_llada import LLaDAModel, LLaDAModelLM

print("=" * 80)
print("Gated Attention 参数加载机制测试")
print("=" * 80)

# ============================================================================
# 1. 创建原始配置（无 gating）
# ============================================================================
print("\n1. 创建原始模型配置（无 gating）...")
config_original = ModelConfig(
    d_model=512,
    n_heads=8,
    n_layers=4,
    headwise_attn_output_gate=False,
    elementwise_attn_output_gate=False,
)

print(f"   d_model: {config_original.d_model}")
print(f"   n_heads: {config_original.n_heads}")
print(f"   n_layers: {config_original.n_layers}")
print(f"   headwise_attn_output_gate: {config_original.headwise_attn_output_gate}")
print(f"   elementwise_attn_output_gate: {config_original.elementwise_attn_output_gate}")

# ============================================================================
# 2. 创建原始模型
# ============================================================================
print("\n2. 创建原始模型...")
config_original.init_device = "cpu"
model_original = LLaDAModel(config_original, init_params=True)

# 获取第一个 block 的参数信息
first_block_original = model_original.blocks[0]
if hasattr(first_block_original, 'att_proj'):
    att_proj_original = first_block_original.att_proj
    print(f"\n   原始模型 att_proj 参数:")
    print(f"   - in_features: {att_proj_original.in_features}")
    print(f"   - out_features: {att_proj_original.out_features}")
    print(f"   - weight shape: {att_proj_original.weight.shape}")
    
    # 计算期望的输出维度
    head_dim = config_original.d_model // config_original.n_heads
    expected_q = config_original.d_model
    expected_k = config_original.effective_n_kv_heads * head_dim
    expected_v = config_original.effective_n_kv_heads * head_dim
    expected_out = expected_q + expected_k + expected_v
    print(f"   - 期望 out_features: {expected_q} (q) + {expected_k} (k) + {expected_v} (v) = {expected_out}")
    print(f"   - 匹配: {att_proj_original.out_features == expected_out}")
    
    # 统计信息
    weight_mean = att_proj_original.weight.mean().item()
    weight_std = att_proj_original.weight.std().item()
    print(f"   - weight 统计: mean={weight_mean:.6f}, std={weight_std:.6f}")

# ============================================================================
# 3. 保存原始模型的 state_dict（模拟预训练权重）
# ============================================================================
print("\n3. 保存原始模型权重（模拟预训练权重）...")
state_dict_original = model_original.state_dict()
print(f"   原始模型参数数量: {len(state_dict_original)}")

# ============================================================================
# 4. 创建 Headwise Gating 配置
# ============================================================================
print("\n4. 创建 Headwise Gating 模型配置...")
config_headwise = ModelConfig(
    d_model=512,
    n_heads=8,
    n_layers=4,
    headwise_attn_output_gate=True,  # 启用 headwise gating
    elementwise_attn_output_gate=False,
)

print(f"   headwise_attn_output_gate: {config_headwise.headwise_attn_output_gate}")
print(f"   额外的门控参数: {config_headwise.n_heads} 个 (每个 head 一个)")

# ============================================================================
# 5. 创建 Headwise Gating 模型
# ============================================================================
print("\n5. 创建 Headwise Gating 模型...")
config_headwise.init_device = "cpu"
model_headwise = LLaDAModel(config_headwise, init_params=True)

first_block_headwise = model_headwise.blocks[0]
if hasattr(first_block_headwise, 'att_proj'):
    att_proj_headwise = first_block_headwise.att_proj
    print(f"\n   Headwise Gating 模型 att_proj 参数:")
    print(f"   - in_features: {att_proj_headwise.in_features}")
    print(f"   - out_features: {att_proj_headwise.out_features}")
    print(f"   - weight shape: {att_proj_headwise.weight.shape}")
    
    # 计算期望的输出维度
    head_dim = config_headwise.d_model // config_headwise.n_heads
    expected_q = config_headwise.d_model + config_headwise.n_heads  # 多了 n_heads 个门控参数
    expected_k = config_headwise.effective_n_kv_heads * head_dim
    expected_v = config_headwise.effective_n_kv_heads * head_dim
    expected_out = expected_q + expected_k + expected_v
    print(f"   - 期望 out_features: {expected_q} (q+gate) + {expected_k} (k) + {expected_v} (v) = {expected_out}")
    print(f"   - 匹配: {att_proj_headwise.out_features == expected_out}")
    
    # 统计信息
    weight_mean = att_proj_headwise.weight.mean().item()
    weight_std = att_proj_headwise.weight.std().item()
    print(f"   - weight 统计 (初始化): mean={weight_mean:.6f}, std={weight_std:.6f}")

# ============================================================================
# 6. 尝试加载原始权重到 Headwise Gating 模型
# ============================================================================
print("\n6. 尝试加载原始权重到 Headwise Gating 模型...")
print("   使用 strict=False 允许部分加载...")

# 加载前的统计信息
before_load_mean = att_proj_headwise.weight.mean().item()
before_load_std = att_proj_headwise.weight.std().item()

# 尝试加载
result = model_headwise.load_state_dict(state_dict_original, strict=False)

# 加载后的统计信息
after_load_mean = att_proj_headwise.weight.mean().item()
after_load_std = att_proj_headwise.weight.std().item()

print(f"\n   加载结果:")
print(f"   - Missing keys 数量: {len(result.missing_keys)}")
print(f"   - Unexpected keys 数量: {len(result.unexpected_keys)}")

if result.missing_keys:
    print(f"\n   Missing keys (部分):")
    for key in result.missing_keys[:10]:
        print(f"     - {key}")
    if len(result.missing_keys) > 10:
        print(f"     ... 还有 {len(result.missing_keys) - 10} 个")

print(f"\n   att_proj.weight 加载前后对比:")
print(f"   - 加载前: mean={before_load_mean:.6f}, std={before_load_std:.6f}")
print(f"   - 加载后: mean={after_load_mean:.6f}, std={after_load_std:.6f}")
print(f"   - 是否改变: {'是' if abs(before_load_mean - after_load_mean) > 1e-6 else '否'}")

if abs(before_load_mean - after_load_mean) <= 1e-6:
    print("\n   ⚠️  att_proj.weight 没有被加载（形状不匹配）")
    print("   ⚠️  参数保持随机初始化状态")
else:
    print("\n   ✓ att_proj.weight 被成功加载")

# ============================================================================
# 7. 创建 Elementwise Gating 配置
# ============================================================================
print("\n" + "=" * 80)
print("7. 创建 Elementwise Gating 模型配置...")
config_elementwise = ModelConfig(
    d_model=512,
    n_heads=8,
    n_layers=4,
    headwise_attn_output_gate=False,
    elementwise_attn_output_gate=True,  # 启用 elementwise gating
)

print(f"   elementwise_attn_output_gate: {config_elementwise.elementwise_attn_output_gate}")
print(f"   额外的门控参数: {config_elementwise.d_model} 个 (每个元素一个)")

# ============================================================================
# 8. 创建 Elementwise Gating 模型
# ============================================================================
print("\n8. 创建 Elementwise Gating 模型...")
config_elementwise.init_device = "cpu"
model_elementwise = LLaDAModel(config_elementwise, init_params=True)

first_block_elementwise = model_elementwise.blocks[0]
if hasattr(first_block_elementwise, 'att_proj'):
    att_proj_elementwise = first_block_elementwise.att_proj
    print(f"\n   Elementwise Gating 模型 att_proj 参数:")
    print(f"   - in_features: {att_proj_elementwise.in_features}")
    print(f"   - out_features: {att_proj_elementwise.out_features}")
    print(f"   - weight shape: {att_proj_elementwise.weight.shape}")
    
    # 计算期望的输出维度
    head_dim = config_elementwise.d_model // config_elementwise.n_heads
    expected_q = config_elementwise.d_model * 2  # 多了 d_model 个门控参数
    expected_k = config_elementwise.effective_n_kv_heads * head_dim
    expected_v = config_elementwise.effective_n_kv_heads * head_dim
    expected_out = expected_q + expected_k + expected_v
    print(f"   - 期望 out_features: {expected_q} (q+gate) + {expected_k} (k) + {expected_v} (v) = {expected_out}")
    print(f"   - 匹配: {att_proj_elementwise.out_features == expected_out}")

# ============================================================================
# 9. 参数数量对比
# ============================================================================
print("\n" + "=" * 80)
print("9. 参数数量对比")
print("=" * 80)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

total_original = count_parameters(model_original)
total_headwise = count_parameters(model_headwise)
total_elementwise = count_parameters(model_elementwise)

print(f"\n原始模型总参数量: {total_original:,}")
print(f"Headwise Gating 模型总参数量: {total_headwise:,}")
print(f"Elementwise Gating 模型总参数量: {total_elementwise:,}")

print(f"\nHeadwise Gating 增加的参数:")
print(f"  - 绝对值: {total_headwise - total_original:,}")
print(f"  - 相对比例: {(total_headwise - total_original) / total_original * 100:.2f}%")

print(f"\nElementwise Gating 增加的参数:")
print(f"  - 绝对值: {total_elementwise - total_original:,}")
print(f"  - 相对比例: {(total_elementwise - total_original) / total_original * 100:.2f}%")

# ============================================================================
# 10. 总结
# ============================================================================
print("\n" + "=" * 80)
print("总结")
print("=" * 80)

print("""
1. 参数形状变化：
   - 原始模型 att_proj: [in=512, out=1536]
   - Headwise Gating: [in=512, out=1544] (+8 门控标量)
   - Elementwise Gating: [in=512, out=2048] (+512 门控值)

2. 参数加载机制：
   - 使用 load_state_dict(strict=False)
   - 形状不匹配的参数不会被加载
   - 保持随机初始化状态 N(0, 0.02)

3. 实际应用建议：
   - 启用 gating 后需要微调
   - 可以手动部分复制权重
   - 或者从头训练门控参数

4. 新增参数初始化：
   - 使用标准的正态分布初始化
   - 初始化策略与原模型一致
   - 符合 Transformer 最佳实践
""")

print("=" * 80)
print("测试完成！")
print("=" * 80)


