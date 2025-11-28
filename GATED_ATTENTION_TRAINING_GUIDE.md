# Gated Attention 微调训练指南

## 概述

本指南说明如何在 LaViDa 模型上进行带 Gated Attention 的 Stage-2 微调训练。

## 修改内容

### 1. 代码修改

已修改的文件：
- `llava/train/train.py`: 添加了 gated attention 支持
  - 在 `ModelArguments` 类中添加了 `gating_mode` 参数
  - 在 `get_model` 函数中添加了 gated attention 配置处理
  - 在 llada 模型加载后添加了部分权重加载逻辑

### 2. 训练脚本

新创建的脚本：
- `scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh`: 适配 4 张 A800 GPU 的训练脚本

## 训练前准备

### 步骤 1: 配置路径

编辑 `scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh`，修改以下路径：

```bash
# 修改这些路径为实际路径
LLADA_8B_INSTRUCT="jacklishufan/lavida-llada-v1.0-instruct"  # 或本地路径
VISION_MODEL_VERSION="google/siglip-so400m-patch14-384"  # 或本地路径
BASE_RUN_NAME="/path/to/stage1/projectors"  # Stage-1 的 projector 路径
```

### 步骤 2: 选择 Gating 模式

在脚本中设置 `GATING_MODE`：
- `"headwise"`: 每个 attention head 一个门控标量（推荐，参数少）
- `"elementwise"`: 每个元素独立门控（参数多，需要更多显存）

### 步骤 3: 检查数据

确保数据已准备好：
```bash
ls data/Open-LLaVA-NeXT/
ls data/VQAv2_train/
ls data/infovqa-v1/
```

## 训练配置说明

### GPU 和 Batch Size

- **GPU 数量**: 4 张 A800
- **每 GPU Batch Size**: 2
- **Gradient Accumulation**: 8
- **有效 Batch Size**: 4 × 2 × 8 = 64

如果显存充足，可以调整：
- 增加 `per_device_train_batch_size` 到 3 或 4
- 相应减少 `gradient_accumulation_steps`

### 学习率

- **主学习率**: 2e-5
- **视觉塔学习率**: 2e-6

### 训练参数

- **Epochs**: 2
- **Max Length**: 4096
- **Save Steps**: 250（每 250 步保存一次）
- **Save Total Limit**: 2（只保留最近 2 个检查点）

## 启动训练

### 方法 1: 直接运行

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa
bash scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh
```

### 方法 2: 后台运行（推荐）

```bash
cd /remote-home1/hxzhuang/cdy/LaViDa
mkdir -p logs
nohup bash scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh > logs/train_gated_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

### 方法 3: 使用 SLURM（如果适用）

```bash
#!/bin/bash
#SBATCH --job-name=lavida_gated
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --time=72:00:00

cd /remote-home1/hxzhuang/cdy/LaViDa
bash scripts/train/exps/cluster/llada-hd-llada-s2-gated.sh
```

## 监控训练

### 查看日志

```bash
# 实时查看日志
tail -f logs/train_gated_*.log

# 查看最新日志
ls -lt logs/train_gated_*.log | head -1 | xargs tail -f
```

### 查看 GPU 使用情况

```bash
watch -n 1 nvidia-smi
```

### 查看 WandB（如果启用）

在浏览器中打开 WandB 项目页面查看训练曲线。

## 训练过程说明

### 1. 模型加载阶段

训练开始时会：
1. 加载预训练模型（带 gated attention 配置）
2. 自动检测到形状不匹配的参数（q_proj/att_proj）
3. 加载原始模型权重进行部分复制
4. 对新增的门控参数进行初始化

你会看到类似输出：
```
================================================================================
开始部分加载 Gated Attention 权重...
================================================================================
部分加载: model.transformer.blocks.0.q_proj.weight (门控维度: 32)
部分加载: model.transformer.blocks.1.q_proj.weight (门控维度: 32)
...
权重加载摘要: 完全加载=XXX, 部分加载=32, 新初始化=XXX, 跳过=XXX
Gated Attention 权重加载完成
================================================================================
```

### 2. 训练阶段

训练会正常进行，所有参数（包括门控参数）都会参与训练。

### 3. 检查点保存

每 250 步会保存检查点到：
```
/outputdir/lavida-stage2-llada-gated-headwise/checkpoint-250/
/outputdir/lavida-stage2-llada-gated-headwise/checkpoint-500/
...
```

## 验证训练结果

### 使用推理脚本验证

修改 `predict_with_gated_attention.py` 中的模型路径：

```python
pretrained = "/outputdir/lavida-stage2-llada-gated-headwise/checkpoint-XXX"
```

然后运行：
```bash
python predict_with_gated_attention.py
```

### 对比原始模型

可以对比：
- 生成质量
- Attention weights 可视化
- 评估指标（如果启用了评估）

## 常见问题

### 1. 显存不足

如果遇到 OOM 错误：
- 减少 `per_device_train_batch_size` 到 1
- 增加 `gradient_accumulation_steps` 到 16
- 启用 CPU offload（修改 `scripts/zero3.json`）

### 2. 训练速度慢

- 检查数据加载是否正常
- 确认 `dataloader_num_workers` 设置合理
- 检查是否有 I/O 瓶颈

### 3. 权重加载失败

如果部分权重加载失败：
- 检查模型路径是否正确
- 确认原始模型可以正常加载
- 查看日志中的错误信息

### 4. 恢复训练

如果训练中断，使用 `--resume_from_checkpoint latest` 会自动从最新检查点恢复。

## 预期训练时间

- **数据量**: 取决于 stage2.yaml 中的数据
- **预计时间**: 2-3 天（4 张 A800，2 epochs）
- **检查点**: 每 250 步保存一次

## 下一步

训练完成后：
1. 使用推理脚本验证模型效果
2. 在评估数据集上测试性能
3. 对比有无 gated attention 的差异
4. 分析 attention weights 的变化

## 参考

- `GATED_ATTENTION_README.md`: Gated Attention 功能说明
- `GATED_ATTENTION_PARAMETER_LOADING.md`: 参数加载机制详解
- `predict_with_gated_attention.py`: 推理脚本示例

