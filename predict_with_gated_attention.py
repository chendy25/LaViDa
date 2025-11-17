import os
from typing import Any
from llava.model.builder import load_pretrained_model

from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle

from PIL import Image
import requests
import copy
import torch
import torch.nn as nn
import math
from llava.model.language_model.llada.generate import generate as llada_generate
from llava.model.language_model.llada.log_likelyhood import get_logits as llada_get_logits
import json
import time
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

pretrained = "jacklishufan/lavida-llada-v1.0-instruct"
model_name = "llava_llada"
device = "cuda"
device_map = "cuda:0"

conv_template = "llada" 
question = DEFAULT_IMAGE_TOKEN + "\nDescribe the image in detail."
conv = copy.deepcopy(conv_templates[conv_template])
conv.append_message(conv.roles[0], question)
conv.append_message(conv.roles[1], None)
prompt_question = conv.get_prompt()
print(prompt_question)

vision_kwargs = None
vision_kwargs = dict(
    mm_vision_tower="google/siglip-so400m-patch14-384",
    mm_resampler_type=None,
    mm_projector_type='mlp2x_gelu',
    mm_hidden_size=1152,
    use_mm_proj=True
)

# ============================================================================
# 关键修改: 添加 overwrite_config 来启用 gated attention
# ============================================================================
# 选择 gating 模式:
# - headwise_attn_output_gate=True: 每个 attention head 一个门控标量
# - elementwise_attn_output_gate=True: 每个元素独立门控
# 注意: 两者不能同时为 True

gating_mode = "headwise"  # 可选: "headwise", "elementwise", "none"

overwrite_config = {}
if gating_mode == "headwise":
    overwrite_config = {
        "headwise_attn_output_gate": True,
        "elementwise_attn_output_gate": False,
    }
    print("\n" + "=" * 80)
    print("启用 Headwise Gated Attention")
    print("每个 attention head 有独立的门控标量")
    print("=" * 80)
elif gating_mode == "elementwise":
    overwrite_config = {
        "headwise_attn_output_gate": False,
        "elementwise_attn_output_gate": True,
    }
    print("\n" + "=" * 80)
    print("启用 Elementwise Gated Attention")
    print("每个元素有独立的门控值")
    print("=" * 80)
else:
    print("\n" + "=" * 80)
    print("不启用 Gated Attention (原始模型)")
    print("=" * 80)

print("\n正在加载模型（带 Gated Attention）...")
print("=" * 80)

# ============================================================================
# 第一步：加载模型（会有形状不匹配的警告，这是正常的）
# ============================================================================
# 注意：当使用 overwrite_config 修改模型配置时，需要：
# 1. 设置 low_cpu_mem_usage=False 避免使用 meta tensor（会导致形状不匹配错误）
# 2. 不使用 device_map（因为 device_map 要求 low_cpu_mem_usage=True）
# 3. 先在 CPU 上加载，稍后手动移动到设备
if gating_mode != "none":
    # 启用 gating 模式
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        pretrained, None, model_name, 
        device_map=None,  # 不使用 device_map，避免与 low_cpu_mem_usage=False 冲突
        vision_kwargs=vision_kwargs, torch_dtype='bfloat16',
        overwrite_config=overwrite_config,
        low_cpu_mem_usage=False  # 关键：避免使用 meta tensor
    )
else:
    # 不使用 gating 模式
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        pretrained, None, model_name, 
        device_map=device_map,
        vision_kwargs=vision_kwargs, torch_dtype='bfloat16',
        overwrite_config=None
    )

# ============================================================================
# 第二步：手动部分加载权重
# ============================================================================
if gating_mode != "none":
    print("\n" + "=" * 80)
    print("开始手动部分加载权重...")
    print("=" * 80)
    
    # 加载预训练模型的 state_dict (不带 gated attention)
    # 方法：先加载一个不带 gating 的原始模型
    print(f"正在加载原始模型（不带 gating）以获取预训练权重...")
    from llava.model.builder import load_pretrained_model as load_pretrained_model_original
    
    _, original_model, _, _ = load_pretrained_model_original(
        pretrained, None, model_name, device_map='cpu',  # 在 CPU 上加载
        vision_kwargs=vision_kwargs, torch_dtype='bfloat16',
        overwrite_config=None  # 不覆盖配置，使用原始模型
    )
    
    # 获取原始模型的 state_dict
    pretrained_state_dict = original_model.state_dict()
    
    # 释放原始模型内存
    del original_model
    torch.cuda.empty_cache()
    print("原始模型权重已加载完成")
    
    # 执行部分权重加载
    initializer_range = model.config.init_std if hasattr(model.config, 'init_std') else 0.02
    
    stats = {
        'fully_loaded': [],
        'partially_loaded': [],
        'initialized': [],
        'skipped': []
    }
    
    # 创建新的 state_dict 用于加载
    new_state_dict = {}
    current_state_dict = model.state_dict()
    
    # 遍历当前模型的所有参数和 buffers
    for name in current_state_dict.keys():
        param = current_state_dict[name].clone()  # 克隆当前参数
        
        if name in pretrained_state_dict:
            pretrained_param = pretrained_state_dict[name]
            
            if param.shape == pretrained_param.shape:
                # 完全匹配，直接加载
                param = pretrained_param.clone()
                new_state_dict[name] = param
                stats['fully_loaded'].append(name)
            else:
                # 形状不匹配，尝试部分加载
                # 支持 att_proj (Sequential block) 和 q_proj (Llama block)
                if ('att_proj' in name or 'q_proj' in name) and 'weight' in name:
                    # weight: (out_features, in_features)
                    new_out, new_in = param.shape
                    old_out, old_in = pretrained_param.shape
                    
                    if new_in == old_in and new_out > old_out:
                        # 复制原始部分
                        param[:old_out, :] = pretrained_param.data
                        # 初始化新增部分（门控部分的weight）
                        # 关键: gate_score = gate_weight @ input (没有bias!)
                        #       我们希望初始时 sigmoid(gate_score) ≈ 1.0
                        #       策略: 初始化为全1的小常数（如0.1/sqrt(d)），使gate_score为正但不太大
                        gate_dim = new_out - old_out
                        # 初始化为小的正常数
                        # 对于input维度4096，0.1/sqrt(4096) ≈ 0.0016
                        # gate_score ≈ 0.0016 * sum(input) ≈ 0.0016 * sqrt(4096) ≈ 0.1 (假设input的norm ≈ sqrt(d))
                        # 这还是太小，sigmoid(0.1) ≈ 0.525
                        # 让我们用更大的值：初始化为 10 / sqrt(d)
                        # gate_score ≈ 10 / sqrt(4096) * sqrt(4096) = 10，sigmoid(10) ≈ 0.9999
                        scale = 10.0 / math.sqrt(new_in)
                        nn.init.constant_(param[old_out:, :], scale)
                        
                        new_state_dict[name] = param
                        
                        stats['partially_loaded'].append({
                            'name': name,
                            'shape': list(param.shape),
                            'loaded_dims': f'[:{old_out}, :]',
                            'initialized_dims': f'[{old_out}:{new_out}, :]',
                            'gate_dim': gate_dim
                        })
                        logging.info(f"⊙ 部分加载: {name}")
                        logging.info(f"  └─ 复制: [:{old_out}, :] from 预训练")
                        logging.info(f"  └─ 初始化: [{old_out}:{new_out}, :] constant({scale:.6f}) 使sigmoid(gate) ≈ 1")
                    else:
                        new_state_dict[name] = param
                        stats['skipped'].append((name, param.shape, pretrained_param.shape))
                        logging.warning(f"✗ 跳过（维度不符合部分加载条件）: {name}")
                        
                elif ('att_proj' in name or 'q_proj' in name) and 'bias' in name:
                    # bias: (out_features,)
                    new_out = param.shape[0]
                    old_out = pretrained_param.shape[0]
                    
                    if new_out > old_out:
                        # 复制原始部分
                        param[:old_out] = pretrained_param.data
                        # 初始化新增部分（门控的bias）
                        # 注意：实际上llada的q_proj没有bias，但这里保留代码以防万一
                        # 如果有bias，初始化为大的正数（如5.0）使sigmoid(gate_score) ≈ 1
                        gate_dim = new_out - old_out
                        nn.init.constant_(param[old_out:], 5.0)
                        
                        new_state_dict[name] = param
                        
                        stats['partially_loaded'].append({
                            'name': name,
                            'shape': list(param.shape),
                            'loaded_dims': f'[:{old_out}]',
                            'initialized_dims': f'[{old_out}:{new_out}]',
                            'gate_dim': gate_dim
                        })
                        logging.info(f"⊙ 部分加载: {name}")
                        logging.info(f"  └─ 复制: [:{old_out}] from 预训练")
                        logging.info(f"  └─ 初始化: [{old_out}:{new_out}] constant(5.0) 使sigmoid(gate) ≈ 1")
                    else:
                        new_state_dict[name] = param
                        stats['skipped'].append((name, param.shape, pretrained_param.shape))
                        logging.warning(f"✗ 跳过: {name}")
                else:
                    new_state_dict[name] = param
                    stats['skipped'].append((name, param.shape, pretrained_param.shape))
        else:
            # 新参数，保持当前初始化
            new_state_dict[name] = param
            stats['initialized'].append(name)
    
    # 加载修改后的 state_dict 回模型
    print("\n正在加载修改后的权重到模型...")
    model.load_state_dict(new_state_dict, strict=False)
    print("权重加载完成")
    
    # 打印摘要
    print("\n" + "=" * 80)
    print("权重加载摘要")
    print("=" * 80)
    print(f"完全加载的参数: {len(stats['fully_loaded'])} 个")
    print(f"部分加载的参数: {len(stats['partially_loaded'])} 个")
    print(f"新初始化的参数: {len(stats['initialized'])} 个")
    print(f"跳过的参数: {len(stats['skipped'])} 个")
    
    if stats['partially_loaded']:
        print("\n部分加载的参数详情:")
        for item in stats['partially_loaded']:
            print(f"  • {item['name']}")
            print(f"    - 形状: {item['shape']}")
            print(f"    - 门控维度大小: {item['gate_dim']}")
    
    if stats['skipped']:
        print(f"\n跳过的参数: {len(stats['skipped'])} 个（非 att_proj 相关的形状不匹配）")
    
    print("=" * 80)
    
    # 清理
    del pretrained_state_dict
    torch.cuda.empty_cache()
    
    # 手动移动模型到 CUDA 设备
    print("\n" + "=" * 80)
    print(f"将模型移动到设备: {device}")
    print("=" * 80)
    model = model.to(device)
    print("模型已成功移动到 CUDA")
else:
    # 当没有使用 gating 时，模型已经在正确的设备上（通过 device_map 参数）
    print("\n" + "=" * 80)
    print("未使用 gating 模式，模型已在正确设备上")
    print("=" * 80)


model.config.headwise_attn_output_gate=True
model.config.elementwise_attn_output_gate=False

print("\n模型配置:")
print(f"  - headwise_attn_output_gate: {model.config.headwise_attn_output_gate}")
print(f"  - elementwise_attn_output_gate: {model.config.elementwise_attn_output_gate}")
print(f"  - n_heads: {model.config.n_heads}")
print(f"  - d_model: {model.config.d_model}")
print(f"  - n_layers: {model.config.n_layers}")

# 打印模型中某一层的 att_proj 或 q_proj 的形状，验证 gating 是否启用
print("\n验证模型参数形状:")
first_block = model.model.transformer.blocks[0]
if hasattr(first_block, 'att_proj'):
    # LLaDASequentialBlock
    out_features = first_block.att_proj.out_features
    in_features = first_block.att_proj.in_features
    print(f"  - Block 0 att_proj: in={in_features}, out={out_features}")
    
    expected_out = model.config.d_model  # q
    expected_out += model.config.effective_n_kv_heads * (model.config.d_model // model.config.n_heads)  # k
    expected_out += model.config.effective_n_kv_heads * (model.config.d_model // model.config.n_heads)  # v
    
    if model.config.headwise_attn_output_gate:
        expected_out += model.config.n_heads  # gate scalars
        print(f"    期望输出维度 (with headwise gating): {expected_out}")
    elif model.config.elementwise_attn_output_gate:
        expected_out += model.config.d_model  # gate elements
        print(f"    期望输出维度 (with elementwise gating): {expected_out}")
    else:
        print(f"    期望输出维度 (no gating): {expected_out}")
    
    print(f"    实际输出维度: {out_features}")
    print(f"    形状匹配: {out_features == expected_out}")
    
elif hasattr(first_block, 'q_proj'):
    # LLaDALlamaBlock
    out_features = first_block.q_proj.out_features
    in_features = first_block.q_proj.in_features
    print(f"  - Block 0 q_proj: in={in_features}, out={out_features}")
    
    expected_out = model.config.d_model
    if model.config.headwise_attn_output_gate:
        expected_out += model.config.n_heads
        print(f"    期望输出维度 (with headwise gating): {expected_out}")
    elif model.config.elementwise_attn_output_gate:
        expected_out += model.config.d_model
        print(f"    期望输出维度 (with elementwise gating): {expected_out}")
    else:
        print(f"    期望输出维度 (no gating): {expected_out}")
    
    print(f"    实际输出维度: {out_features}")
    print(f"    形状匹配: {out_features == expected_out}")

print("=" * 80)

model.eval()
model.tie_weights()
model.to(torch.bfloat16)

image = Image.open('images/dog.png').convert('RGB')
image_tensor = process_images([image], image_processor, model.config)
image_tensor = [_image.to(dtype=torch.bfloat16, device=device) for _image in image_tensor]

input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
image_sizes = [image.size]

# Warmup
print("\n正在预热模型...")
_ = model.generate(
    input_ids,
    images=image_tensor,
    image_sizes=image_sizes,
    do_sample=False,
    temperature=0,
    max_new_tokens=64,
    block_length=64,
    step_ratio=1.0,
    tokenizer=tokenizer,
    prefix_lm=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("开始推理 (with Gated Attention)...")
print("=" * 80)

t0 = time.time()
# 使用 output_attentions=True 并指定保存目录
attention_dir = f'attentions_gated_{gating_mode}' if gating_mode != "none" else 'attentions_no_gating'
cont, hist = model.generate(
    input_ids,
    images=image_tensor,
    image_sizes=image_sizes,
    do_sample=False,
    temperature=0.1,
    max_new_tokens=64,
    block_length=64,
    step_ratio=0.5,  # 32 steps
    tokenizer=tokenizer,
    prefix_lm=True,
    verbose=True,
    schedule='shift',
    output_attentions=True,  # 启用 attention weights 保存
    save_attention_dir=attention_dir,  # 保存目录
)
t1 = time.time()

text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)
text_outputs = [text_output.lstrip('!') for text_output in text_outputs]

print("\n" + "=" * 80)
print("生成结果:")
print("=" * 80)
print(text_outputs[0])

print("\n" + "=" * 80)
print(f"推理耗时: {t1-t0:.2f} 秒")
print("=" * 80)

print("\n" + "=" * 80)
print("历史记录:")
print("=" * 80)
for i, v in enumerate(hist):
    decoded = tokenizer.batch_decode(v, skip_special_tokens=False)[0]
    decoded = decoded.lstrip('!').replace("<|mdm_mask|>", '*')
    print(f"Step {i}: {decoded}")

print("\n" + "=" * 80)
print(f"Attention weights 已保存到 '{attention_dir}' 目录")
print("文件格式: step_0.npz, step_1.npz, ..., step_31.npz")
print("=" * 80)

# 验证保存的文件
import numpy as np
if os.path.exists(attention_dir):
    files = sorted([f for f in os.listdir(attention_dir) if f.endswith('.npz')])
    print(f"\n共保存了 {len(files)} 个 attention weight 文件:")
    for i, f in enumerate(files[:5]):  # 只显示前5个
        file_path = os.path.join(attention_dir, f)
        data = np.load(file_path)
        print(f"  {f}: keys = {list(data.keys())}")
        if len(list(data.keys())) > 0:
            first_key = list(data.keys())[0]
            print(f"    {first_key} shape: {data[first_key].shape}")
    if len(files) > 5:
        print(f"  ... 还有 {len(files) - 5} 个文件")

print("\n" + "=" * 80)
print("总结:")
print("=" * 80)
print(f"Gating 模式: {gating_mode}")
if gating_mode == "headwise":
    print("  - 每个 attention head 有一个门控标量")
    print("  - 门控应用: att = att * sigmoid(gate_score)")
    print(f"  - 额外参数数量: 每层 {model.config.n_heads} 个门控值")
elif gating_mode == "elementwise":
    print("  - 每个 attention 输出元素有一个门控值")
    print("  - 门控应用: att = att * sigmoid(gate_score)")
    print(f"  - 额外参数数量: 每层 {model.config.d_model} 个门控值")
else:
    print("  - 未启用 gating")
print("=" * 80)

