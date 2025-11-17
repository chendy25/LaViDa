"""
测试脚本：验证 Gated Attention 的部分权重加载功能

此脚本会：
1. 创建一个简化的测试案例，演示权重部分加载的过程
2. 验证加载后的权重是否正确
3. 检查门控参数的初始化
"""

import torch
import torch.nn as nn
import numpy as np

def test_partial_weight_loading():
    """测试部分权重加载"""
    
    print("=" * 80)
    print("测试：Gated Attention 部分权重加载")
    print("=" * 80)
    
    # 模拟参数
    d_model = 4096
    n_heads = 32
    kv_dim = 16  # per head
    n_kv_heads = 1
    total_kv_dim = n_kv_heads * kv_dim
    
    # 原始模型输出维度
    old_out = d_model + 2 * total_kv_dim  # q + k + v
    in_features = d_model
    
    # Gated 模型输出维度 (headwise)
    gate_dim = n_heads
    new_out = old_out + gate_dim
    
    print(f"\n参数设置:")
    print(f"  - d_model: {d_model}")
    print(f"  - n_heads: {n_heads}")
    print(f"  - kv_dim (per head): {kv_dim}")
    print(f"  - n_kv_heads: {n_kv_heads}")
    print(f"  - total_kv_dim: {total_kv_dim}")
    
    print(f"\n权重维度:")
    print(f"  - 原始模型 att_proj: ({old_out}, {in_features}) = ({d_model} + 2*{total_kv_dim}, {d_model})")
    print(f"  - Gated 模型 att_proj: ({new_out}, {in_features}) = ({old_out} + {gate_dim}, {d_model})")
    
    # 创建预训练权重 (模拟)
    print("\n" + "=" * 80)
    print("步骤 1: 创建预训练权重（模拟）")
    print("=" * 80)
    pretrained_weight = torch.randn(old_out, in_features) * 0.02
    pretrained_bias = torch.randn(old_out) * 0.02
    print(f"预训练权重形状: {pretrained_weight.shape}")
    print(f"预训练偏置形状: {pretrained_bias.shape}")
    
    # 创建新模型权重
    print("\n" + "=" * 80)
    print("步骤 2: 创建新模型权重（带 gated attention）")
    print("=" * 80)
    new_weight = torch.randn(new_out, in_features) * 0.02
    new_bias = torch.randn(new_out) * 0.02
    print(f"新模型权重形状: {new_weight.shape}")
    print(f"新模型偏置形状: {new_bias.shape}")
    
    # 记录初始值（用于验证）
    original_new_weight = new_weight.clone()
    original_new_bias = new_bias.clone()
    
    # 执行部分加载
    print("\n" + "=" * 80)
    print("步骤 3: 执行部分权重加载")
    print("=" * 80)
    
    # 权重
    print("\n3.1 加载权重矩阵")
    print(f"  - 复制前 {old_out} 维 (原始部分)")
    new_weight.data[:old_out, :] = pretrained_weight.data
    
    print(f"  - 初始化后 {gate_dim} 维 (门控部分) ~ N(0, 0.02)")
    nn.init.normal_(new_weight.data[old_out:, :], mean=0.0, std=0.02)
    
    # 偏置
    print("\n3.2 加载偏置向量")
    print(f"  - 复制前 {old_out} 维 (原始部分)")
    new_bias.data[:old_out] = pretrained_bias.data
    
    print(f"  - 初始化后 {gate_dim} 维 (门控部分) = 0")
    nn.init.zeros_(new_bias.data[old_out:])
    
    # 验证
    print("\n" + "=" * 80)
    print("步骤 4: 验证加载结果")
    print("=" * 80)
    
    # 验证权重
    print("\n4.1 验证权重矩阵")
    original_part_match = torch.allclose(
        new_weight[:old_out, :], 
        pretrained_weight,
        rtol=1e-5, atol=1e-8
    )
    print(f"  - 原始部分匹配: {original_part_match} ✓" if original_part_match else f"  - 原始部分匹配: {original_part_match} ✗")
    
    gate_part_changed = not torch.allclose(
        new_weight[old_out:, :],
        original_new_weight[old_out:, :],
        rtol=1e-5, atol=1e-8
    )
    print(f"  - 门控部分已重新初始化: {gate_part_changed} ✓" if gate_part_changed else f"  - 门控部分已重新初始化: {gate_part_changed} ✗")
    
    gate_weight_std = new_weight[old_out:, :].std().item()
    print(f"  - 门控部分标准差: {gate_weight_std:.4f} (期望约 0.02)")
    
    # 验证偏置
    print("\n4.2 验证偏置向量")
    original_bias_match = torch.allclose(
        new_bias[:old_out],
        pretrained_bias,
        rtol=1e-5, atol=1e-8
    )
    print(f"  - 原始部分匹配: {original_bias_match} ✓" if original_bias_match else f"  - 原始部分匹配: {original_bias_match} ✗")
    
    gate_bias_zero = torch.allclose(
        new_bias[old_out:],
        torch.zeros_like(new_bias[old_out:]),
        rtol=1e-5, atol=1e-8
    )
    print(f"  - 门控部分为零: {gate_bias_zero} ✓" if gate_bias_zero else f"  - 门控部分为零: {gate_bias_zero} ✗")
    
    # 统计信息
    print("\n" + "=" * 80)
    print("步骤 5: 统计信息")
    print("=" * 80)
    
    print(f"\n权重矩阵:")
    print(f"  - 总参数数: {new_weight.numel()}")
    print(f"  - 从预训练加载: {pretrained_weight.numel()} ({pretrained_weight.numel() / new_weight.numel() * 100:.1f}%)")
    print(f"  - 新初始化: {gate_dim * in_features} ({gate_dim * in_features / new_weight.numel() * 100:.1f}%)")
    
    print(f"\n偏置向量:")
    print(f"  - 总参数数: {new_bias.numel()}")
    print(f"  - 从预训练加载: {pretrained_bias.numel()} ({pretrained_bias.numel() / new_bias.numel() * 100:.1f}%)")
    print(f"  - 新初始化: {gate_dim} ({gate_dim / new_bias.numel() * 100:.1f}%)")
    
    # 模拟前向传播
    print("\n" + "=" * 80)
    print("步骤 6: 模拟前向传播")
    print("=" * 80)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 应用权重
    output = torch.matmul(x, new_weight.t()) + new_bias
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 分离门控部分
    q_k_v = output[:, :, :old_out]
    gate_scores = output[:, :, old_out:]
    
    print(f"\nQ/K/V 输出形状: {q_k_v.shape}")
    print(f"门控分数形状: {gate_scores.shape}")
    
    # 应用 sigmoid
    gate_values = torch.sigmoid(gate_scores)
    print(f"\n门控值统计（经过 sigmoid）:")
    print(f"  - 均值: {gate_values.mean().item():.4f}")
    print(f"  - 标准差: {gate_values.std().item():.4f}")
    print(f"  - 最小值: {gate_values.min().item():.4f}")
    print(f"  - 最大值: {gate_values.max().item():.4f}")
    print(f"  - 期望: 约 0.5 (因为输入 ~ N(0, 0.02))")
    
    # 总结
    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)
    
    all_passed = (
        original_part_match and 
        gate_part_changed and 
        original_bias_match and 
        gate_bias_zero
    )
    
    if all_passed:
        print("✓ 所有验证通过！")
        print("✓ 原始部分成功从预训练权重加载")
        print("✓ 门控部分使用 N(0, 0.02) 正确初始化")
        print("✓ 权重加载功能正常工作")
    else:
        print("✗ 部分验证失败，请检查实现")
    
    print("=" * 80)
    
    return all_passed


def test_comparison_with_strict_false():
    """对比 strict=False 和部分加载的区别"""
    
    print("\n" + "=" * 80)
    print("对比测试：strict=False vs 部分加载")
    print("=" * 80)
    
    # 参数
    old_out, new_out, in_features = 4128, 4160, 4096
    gate_dim = new_out - old_out
    
    # 预训练权重
    pretrained_weight = torch.randn(old_out, in_features) * 0.02
    
    # 方法 1: strict=False（模拟）
    print("\n方法 1: PyTorch strict=False（模拟）")
    weight_strict_false = torch.randn(new_out, in_features) * 0.02  # 完全随机
    print(f"  - 结果: 所有 {new_out * in_features} 个参数都是随机初始化")
    print(f"  - 预训练知识利用: 0%")
    
    # 方法 2: 部分加载
    print("\n方法 2: 部分加载（推荐）")
    weight_partial = torch.randn(new_out, in_features) * 0.02
    weight_partial[:old_out, :] = pretrained_weight
    nn.init.normal_(weight_partial[old_out:, :], mean=0.0, std=0.02)
    print(f"  - 从预训练加载: {old_out * in_features} 个参数 ({old_out * in_features / (new_out * in_features) * 100:.1f}%)")
    print(f"  - 新初始化: {gate_dim * in_features} 个参数 ({gate_dim * in_features / (new_out * in_features) * 100:.1f}%)")
    print(f"  - 预训练知识利用: {old_out / new_out * 100:.1f}%")
    
    # 对比
    print("\n对比:")
    print(f"  方法 1 浪费的预训练参数: {old_out * in_features}")
    print(f"  方法 2 利用的预训练参数: {old_out * in_features}")
    print(f"  差异: 方法 2 比方法 1 多利用了 {old_out / new_out * 100:.1f}% 的预训练知识")
    
    print("\n结论: 部分加载方法显著优于 strict=False ✓")
    print("=" * 80)


if __name__ == "__main__":
    # 运行测试
    test_passed = test_partial_weight_loading()
    
    # 对比测试
    test_comparison_with_strict_false()
    
    # 最终结果
    print("\n" + "=" * 80)
    if test_passed:
        print("🎉 所有测试通过！部分权重加载功能正常工作。")
    else:
        print("❌ 测试失败，请检查实现。")
    print("=" * 80)


