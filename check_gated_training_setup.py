#!/usr/bin/env python3
"""
快速检查 Gated Attention 训练配置是否正确
"""

import os
import sys

def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if os.path.exists(filepath):
        print(f"✓ {description}: {filepath}")
        return True
    else:
        print(f"✗ {description} 不存在: {filepath}")
        return False

def check_training_script():
    """检查训练脚本"""
    script_path = "scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh"
    if not check_file_exists(script_path, "训练脚本"):
        return False
    
    # 检查脚本内容
    with open(script_path, 'r') as f:
        content = f.read()
        checks = [
            ("NUM_GPUS=4", "GPU 数量设置为 4"),
            ("GATING_MODE", "Gating 模式配置"),
            ("--gating_mode", "Gating 参数传递"),
            ("per_device_train_batch_size 2", "Batch size 配置"),
            ("gradient_accumulation_steps 8", "Gradient accumulation 配置"),
        ]
        
        all_ok = True
        for check_str, desc in checks:
            if check_str in content:
                print(f"  ✓ {desc}")
            else:
                print(f"  ✗ {desc} 未找到")
                all_ok = False
        
        return all_ok

def check_train_py_modifications():
    """检查 train.py 的修改"""
    train_py_path = "llava/train/train.py"
    if not check_file_exists(train_py_path, "训练代码"):
        return False
    
    with open(train_py_path, 'r') as f:
        content = f.read()
        checks = [
            ("gating_mode", "gating_mode 参数"),
            ("headwise_attn_output_gate", "headwise gating 配置"),
            ("部分加载 Gated Attention 权重", "部分权重加载逻辑"),
        ]
        
        all_ok = True
        for check_str, desc in checks:
            if check_str in content:
                print(f"  ✓ {desc}")
            else:
                print(f"  ✗ {desc} 未找到")
                all_ok = False
        
        return all_ok

def check_data_paths():
    """检查数据路径"""
    data_paths = [
        ("data/Open-LLaVA-NeXT", "Open-LLaVA-NeXT 数据"),
        ("scripts/train/stage2.yaml", "Stage-2 数据配置"),
    ]
    
    all_ok = True
    for path, desc in data_paths:
        if os.path.exists(path):
            print(f"✓ {desc}: {path}")
        else:
            print(f"✗ {desc} 不存在: {path}")
            all_ok = False
    
    return all_ok

def main():
    print("=" * 80)
    print("Gated Attention 训练配置检查")
    print("=" * 80)
    print()
    
    results = []
    
    print("1. 检查训练脚本...")
    results.append(check_training_script())
    print()
    
    print("2. 检查 train.py 修改...")
    results.append(check_train_py_modifications())
    print()
    
    print("3. 检查数据路径...")
    results.append(check_data_paths())
    print()
    
    print("=" * 80)
    if all(results):
        print("✓ 所有检查通过！可以开始训练。")
        print()
        print("下一步:")
        print("1. 编辑 scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh")
        print("2. 修改模型路径和 BASE_RUN_NAME")
        print("3. 运行: bash scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh")
    else:
        print("✗ 部分检查未通过，请检查上述问题。")
    print("=" * 80)

if __name__ == "__main__":
    main()

