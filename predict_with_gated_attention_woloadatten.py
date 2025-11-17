import os
from llava.model.builder import load_pretrained_model

from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle

from PIL import Image
import requests
import copy
import torch
import torch.nn as nn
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

print("\n正在加载模型...")
print("=" * 80)

tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained, None, model_name, device_map=device_map, 
    vision_kwargs=vision_kwargs, torch_dtype='bfloat16',
    overwrite_config=overwrite_config if overwrite_config else None
)
model.config.headwise_attn_output_gate = True
model.config.elementwise_attn_output_gate = False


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

