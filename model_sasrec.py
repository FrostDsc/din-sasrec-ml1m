"""
SASRec (Self-Attentive Sequential Recommendation) 手写实现
论文: https://arxiv.org/abs/1808.09781
核心: 用 Transformer 的 Self-Attention 建模用户行为序列，预测下一个物品
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PointWiseFeedForward(nn.Module):
    """Transformer 中的前馈网络: Linear -> ReLU -> Linear"""
    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 4)
        self.fc2 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class SASRec(nn.Module):
    """
    SASRec 模型
    
    结构:
      1. Item Embedding + Positional Embedding
      2. N层 Transformer Encoder (Multi-Head Self-Attention + FFN)
      3. 输出层: 与所有物品embedding做内积，预测下一个物品
    
    注意: 使用 causal mask 防止看到未来信息
    """
    def __init__(self, n_items, hidden_dim=64, num_blocks=2, num_heads=2,
                 max_seq_len=50, dropout=0.2):
        super().__init__()
        self.n_items = n_items
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.max_seq_len = max_seq_len
        
        # Item Embedding (同时用于输入和输出)
        self.item_emb = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        
        # Positional Embedding
        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)
        
        # Dropout
        self.emb_dropout = nn.Dropout(dropout)
        
        # Transformer Blocks
        self.attention_layers = nn.ModuleList()
        self.norm_layers1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers2 = nn.ModuleList()
        
        for _ in range(num_blocks):
            self.attention_layers.append(
                nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
            )
            self.norm_layers1.append(nn.LayerNorm(hidden_dim))
            self.ffn_layers.append(PointWiseFeedForward(hidden_dim, dropout))
            self.norm_layers2.append(nn.LayerNorm(hidden_dim))
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.01)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
    
    def _get_causal_mask(self, seq_len, device):
        """生成因果mask，防止attention看到未来位置"""
        # (seq_len, seq_len) 上三角为True（要mask掉）
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask
    
    def forward(self, item_seq):
        """
        参数:
          item_seq: (B, seq_len)  用户历史物品序列，padding用0
        输出:
          output: (B, seq_len, hidden_dim)  每个位置的表示
        """
        B, seq_len = item_seq.size()
        device = item_seq.device
        
        # Item Embedding
        item_e = self.item_emb(item_seq)  # (B, seq_len, hidden_dim)
        
        # Positional Embedding
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, -1)
        pos_e = self.pos_emb(positions)   # (B, seq_len, hidden_dim)
        
        # 相加 + dropout
        seq = self.emb_dropout(item_e + pos_e)
        
        # Causal Mask
        causal_mask = self._get_causal_mask(seq_len, device)
        
        # Key Padding Mask: 忽略padding位置
        key_padding_mask = (item_seq == 0)  # (B, seq_len)
        
        # Transformer Blocks
        for i in range(self.num_blocks):
            # Self-Attention
            seq_norm = self.norm_layers1[i](seq)
            att_out, _ = self.attention_layers[i](
                seq_norm, seq_norm, seq_norm,
                attn_mask=causal_mask,
                key_padding_mask=key_padding_mask,
                need_weights=False
            )
            seq = seq + att_out  # 残差连接
            
            # FFN
            seq_norm = self.norm_layers2[i](seq)
            ffn_out = self.ffn_layers[i](seq_norm)
            seq = seq + ffn_out  # 残差连接
        
        return seq  # (B, seq_len, hidden_dim)
    
    def predict(self, item_seq, target_items=None):
        """
        预测下一个物品。
        
        参数:
          item_seq: (B, seq_len)
          target_items: (B,) 或 None。如果提供，只计算这些物品的分数。
        输出:
          scores: (B, n_items) 如果target_items=None
                  (B,) 如果target_items提供
        """
        output = self.forward(item_seq)          # (B, seq_len, hidden_dim)
        final_repr = output[:, -1, :]            # 取最后一个位置的表示 (B, hidden_dim)
        
        if target_items is not None:
            # 只计算目标物品的分数（用于训练或评估特定样本）
            target_emb = self.item_emb(target_items)  # (B, hidden_dim)
            scores = torch.sum(final_repr * target_emb, dim=-1)  # (B,)
        else:
            # 计算与所有物品的内积（用于全量排序）
            all_item_emb = self.item_emb.weight[1:]   # (n_items, hidden_dim)，去掉padding_idx=0
            scores = torch.matmul(final_repr, all_item_emb.t())  # (B, n_items)
        
        return scores
