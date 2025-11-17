import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import os
import gc

def visualize_attention_step(recovered_attentions, step_idx, save_dir="./attention_map", downsample_k=36):
    """
    可视化单个step的attention maps
    recovered_attentions: [32, 1, 32, 3758, 3758] - [layers, batch, heads, Q, K]
    """
    os.makedirs(save_dir, exist_ok=True)
    
    num_layers = recovered_attentions.shape[0]  # 32
    q_len = recovered_attentions.shape[3]       # 3758
    k_len = recovered_attentions.shape[4]       # 3758
    
    for layer_idx in range(num_layers):
        layer_dir = os.path.join(save_dir, f"layer{layer_idx+1}")
        os.makedirs(layer_dir, exist_ok=True)
        
        # 提取单层attention: [1, 32, 3758, 3758] -> [32, 3758, 3758]
        layer_att = recovered_attentions[layer_idx, 0]  # [32, 3758, 3758]
        
        # 对所有head取平均: [32, 3758, 3758] -> [3758, 3758]
        att_avg = layer_att.mean(dim=0)  # [Q, K]
        
        # Downsample K维度
        if k_len % downsample_k != 0:
            pad_len = downsample_k - (k_len % downsample_k)
            att_avg = torch.nn.functional.pad(att_avg, (0, pad_len), value=0)
            new_k_len = (k_len + pad_len) // downsample_k
        else:
            new_k_len = k_len // downsample_k
            
        # Reshape and downsample: [Q, K] -> [Q, new_K]
        att_down = att_avg.view(q_len, new_k_len, downsample_k).mean(dim=2)
        
        # 创建热力图
        plt.figure(figsize=(12, 10))
        sns.heatmap(att_down.to(torch.float32).cpu().numpy(), 
                   cmap="viridis", 
                   cbar_kws={'label': 'Attention Weight'})
        plt.title(f"Layer {layer_idx+1}, Step {step_idx}")
        plt.xlabel(f"Key Tokens (downsampled by {downsample_k})")
        plt.ylabel("Query Tokens")
        plt.tight_layout()
        
        # 保存图片
        fname = os.path.join(layer_dir, f"step{step_idx}.jpg")
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        
        # 清理内存
        del layer_att, att_avg, att_down
        
    print(f"Step {step_idx} visualization completed")

# 主循环 - 使用float16并添加内存管理
for i in range(0, 24):
    print(f"Processing step {i}...")
    
    loaded_data = np.load(f"./step_{i}.npz")
    scale = loaded_data['scale']
    zero_point = loaded_data['zero_point']
    
    # 转换为float16以节省内存
    recovered_attentions = (torch.from_numpy(loaded_data['quantized_attentions']).half() - zero_point) * scale
    print(f"Step {i} shape: {recovered_attentions.shape}")
    
    # 可视化当前step
    visualize_attention_step(recovered_attentions, i)
    
    # 立即清理内存
    del recovered_attentions, loaded_data, scale, zero_point
    gc.collect()
    
print("All steps processed!")