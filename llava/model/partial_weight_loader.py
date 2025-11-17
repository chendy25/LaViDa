"""
部分权重加载器
用于加载预训练权重到带有 gated attention 的模型中
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class PartialWeightLoader:
    """
    部分权重加载器：
    1. 对于原始部分的参数（如 att_proj/q_proj 的前 d_model 部分），从预训练权重中复制
    2. 对于新增的门控部分参数，使用正态分布 N(0, initializer_range) 初始化
    """
    
    def __init__(self, model, pretrained_state_dict: Dict[str, torch.Tensor], 
                 initializer_range: float = 0.02):
        """
        Args:
            model: 带有 gated attention 的新模型
            pretrained_state_dict: 预训练模型的 state_dict
            initializer_range: 初始化标准差（默认 0.02，与 Qwen3 相同）
        """
        self.model = model
        self.pretrained_state_dict = pretrained_state_dict
        self.initializer_range = initializer_range
        self.stats = {
            'fully_loaded': [],      # 完全匹配并加载的参数
            'partially_loaded': [],  # 部分加载的参数
            'initialized': [],       # 新初始化的参数
            'skipped': []           # 跳过的参数
        }
    
    def load_weights(self, verbose: bool = True):
        """
        加载权重到模型中
        
        Args:
            verbose: 是否打印详细信息
        """
        model_state_dict = self.model.state_dict()
        
        for name, param in model_state_dict.items():
            if name in self.pretrained_state_dict:
                pretrained_param = self.pretrained_state_dict[name]
                
                # 检查形状是否完全匹配
                if param.shape == pretrained_param.shape:
                    # 完全匹配，直接加载
                    param.data.copy_(pretrained_param.data)
                    self.stats['fully_loaded'].append(name)
                    if verbose:
                        logger.info(f"✓ 完全加载: {name} {list(param.shape)}")
                else:
                    # 形状不匹配，尝试部分加载
                    if self._is_gated_attention_weight(name):
                        self._partial_load_gated_weight(name, param, pretrained_param, verbose)
                    else:
                        # 其他不匹配的参数，跳过
                        self.stats['skipped'].append((name, param.shape, pretrained_param.shape))
                        if verbose:
                            logger.warning(f"✗ 形状不匹配，跳过: {name} - 新模型: {list(param.shape)}, 预训练: {list(pretrained_param.shape)}")
            else:
                # 预训练模型中没有的参数，使用默认初始化
                self.stats['initialized'].append(name)
                if verbose:
                    logger.info(f"⊕ 新参数（保持初始化）: {name} {list(param.shape)}")
        
        return self.stats
    
    def _is_gated_attention_weight(self, name: str) -> bool:
        """
        判断是否是 gated attention 相关的权重
        """
        # 检查是否是 att_proj 或 q_proj（LLaDa 中）
        if 'att_proj.weight' in name or 'att_proj.bias' in name:
            return True
        # 注意：LLaDa 可能使用不同的命名
        return False
    
    def _partial_load_gated_weight(self, name: str, new_param: torch.Tensor, 
                                   pretrained_param: torch.Tensor, verbose: bool):
        """
        部分加载 gated attention 权重
        
        对于 q_proj/att_proj:
        - Headwise gating: 输出维度从 d_model 增加到 d_model + n_heads
        - Elementwise gating: 输出维度从 d_model 增加到 d_model * 2
        
        策略：
        1. 复制原始部分（前 d_model 维）
        2. 新增部分（门控维）使用 N(0, initializer_range) 初始化
        """
        config = self.model.config
        
        # 检查是权重还是偏置
        is_weight = 'weight' in name
        
        if is_weight:
            # 权重矩阵形状: (out_features, in_features)
            new_out, new_in = new_param.shape
            old_out, old_in = pretrained_param.shape
            
            # 输入维度应该相同
            if new_in != old_in:
                logger.warning(f"输入维度不匹配: {name} - 新: {new_in}, 旧: {old_in}")
                self.stats['skipped'].append((name, new_param.shape, pretrained_param.shape))
                return
            
            # 确定原始输出维度（d_model）
            d_model = config.d_model
            
            # 复制原始部分
            new_param.data[:old_out, :] = pretrained_param.data
            
            # 初始化新增部分（门控部分）
            gate_dim = new_out - old_out
            nn.init.normal_(new_param.data[old_out:, :], mean=0.0, std=self.initializer_range)
            
            self.stats['partially_loaded'].append({
                'name': name,
                'shape': list(new_param.shape),
                'loaded_dims': f'[:{old_out}, :]',
                'initialized_dims': f'[{old_out}:{new_out}, :]',
                'gate_dim': gate_dim
            })
            
            if verbose:
                logger.info(f"⊙ 部分加载: {name}")
                logger.info(f"  └─ 复制部分: [:{old_out}, :] from 预训练权重")
                logger.info(f"  └─ 初始化部分: [{old_out}:{new_out}, :] ~ N(0, {self.initializer_range}) (门控维度: {gate_dim})")
        
        else:
            # 偏置向量形状: (out_features,)
            new_out = new_param.shape[0]
            old_out = pretrained_param.shape[0]
            
            # 复制原始部分
            new_param.data[:old_out] = pretrained_param.data
            
            # 初始化新增部分为 0（与 Qwen3 的偏置初始化策略一致）
            gate_dim = new_out - old_out
            nn.init.zeros_(new_param.data[old_out:])
            
            self.stats['partially_loaded'].append({
                'name': name,
                'shape': list(new_param.shape),
                'loaded_dims': f'[:{old_out}]',
                'initialized_dims': f'[{old_out}:{new_out}]',
                'gate_dim': gate_dim
            })
            
            if verbose:
                logger.info(f"⊙ 部分加载: {name}")
                logger.info(f"  └─ 复制部分: [:{old_out}] from 预训练权重")
                logger.info(f"  └─ 初始化部分: [{old_out}:{new_out}] = 0 (门控维度: {gate_dim})")
    
    def print_summary(self):
        """打印加载摘要"""
        print("\n" + "=" * 80)
        print("权重加载摘要")
        print("=" * 80)
        print(f"完全加载的参数: {len(self.stats['fully_loaded'])} 个")
        print(f"部分加载的参数: {len(self.stats['partially_loaded'])} 个")
        print(f"新初始化的参数: {len(self.stats['initialized'])} 个")
        print(f"跳过的参数: {len(self.stats['skipped'])} 个")
        
        if self.stats['partially_loaded']:
            print("\n部分加载的参数详情:")
            for item in self.stats['partially_loaded']:
                print(f"  • {item['name']}")
                print(f"    - 形状: {item['shape']}")
                print(f"    - 加载维度: {item['loaded_dims']}")
                print(f"    - 初始化维度: {item['initialized_dims']}")
                print(f"    - 门控维度大小: {item['gate_dim']}")
        
        if self.stats['skipped']:
            print("\n跳过的参数（形状不匹配）:")
            for name, new_shape, old_shape in self.stats['skipped']:
                print(f"  • {name}")
                print(f"    - 新模型形状: {list(new_shape)}")
                print(f"    - 预训练模型形状: {list(old_shape)}")
        
        print("=" * 80)


def load_model_with_partial_weights(model, pretrained_model_path_or_dict, 
                                    initializer_range: float = 0.02,
                                    verbose: bool = True):
    """
    便捷函数：加载预训练权重到带有 gated attention 的模型
    
    Args:
        model: 带有 gated attention 的新模型
        pretrained_model_path_or_dict: 预训练模型路径或 state_dict
        initializer_range: 初始化标准差（默认 0.02）
        verbose: 是否打印详细信息
    
    Returns:
        stats: 加载统计信息
    """
    # 加载预训练 state_dict
    if isinstance(pretrained_model_path_or_dict, dict):
        pretrained_state_dict = pretrained_model_path_or_dict
    else:
        pretrained_state_dict = torch.load(pretrained_model_path_or_dict, map_location='cpu')
        if 'state_dict' in pretrained_state_dict:
            pretrained_state_dict = pretrained_state_dict['state_dict']
    
    # 创建加载器并加载
    loader = PartialWeightLoader(model, pretrained_state_dict, initializer_range)
    stats = loader.load_weights(verbose=verbose)
    
    if verbose:
        loader.print_summary()
    
    return stats


