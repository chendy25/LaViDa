import os
from llava.model.builder import load_pretrained_model

from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle

from PIL import Image
import requests
import copy
import torch
from llava.model.language_model.llada.generate import generate as llada_generate
from llava.model.language_model.llada.log_likelyhood import get_logits as llada_get_logits
import json
import time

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

tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained, None, model_name, device_map=device_map, 
    vision_kwargs=vision_kwargs, torch_dtype='bfloat16'
)

model.eval()
model.tie_weights()
model.to(torch.bfloat16)

image = Image.open('images/dog.png').convert('RGB')
image_tensor = process_images([image], image_processor, model.config)
image_tensor = [_image.to(dtype=torch.bfloat16, device=device) for _image in image_tensor]

input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
image_sizes = [image.size]

# Warmup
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

print("=" * 80)
print("开始推理并保存 attention weights...")
print("=" * 80)

t0 = time.time()
# 使用 output_attentions=True 并指定保存目录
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
    save_attention_dir='attentions',  # 保存目录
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
print("Attention weights 已保存到 'attentions' 目录")
print("文件格式: step_0.npz, step_1.npz, ..., step_31.npz")
print("=" * 80)

# 验证保存的文件
import numpy as np
attention_dir = 'attentions'
if os.path.exists(attention_dir):
    files = sorted([f for f in os.listdir(attention_dir) if f.endswith('.npz')])
    print(f"\n共保存了 {len(files)} 个 attention weight 文件:")
    for i, f in enumerate(files[:5]):  # 只显示前5个
        file_path = os.path.join(attention_dir, f)
        data = np.load(file_path)
        print(f"  {f}: keys = {list(data.keys())}")
    if len(files) > 5:
        print(f"  ... 还有 {len(files) - 5} 个文件")

