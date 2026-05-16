"""
DIN (Deep Interest Network) 手写实现
论文: https://arxiv.org/abs/1706.06978
核心: Activation Unit 用注意力机制从用户历史中提取与候选物品相关的兴趣
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivationUnit(nn.Module):
    """
    DIN 的注意力单元。
    输入: 候选物品embedding + 历史物品embedding + 两者外积
    输出: 该历史物品对候选物品的注意力权重 (标量)
    """
    def __init__(self, embed_dim):
        super().__init__()
        # 输入: [候选emb, 历史emb, 候选-历史差, 候选*历史元素积] = 4 * embed_dim
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, candidate_emb, history_emb):
        """
        candidate_emb: (B, 1, embed_dim)
        history_emb:   (B, seq_len, embed_dim)
        输出: attention_weights (B, seq_len, 1)
        """
        # 扩展候选物品到序列长度
        candidate_expanded = candidate_emb.expand(-1, history_emb.size(1), -1)
        
        # 拼接特征: [候选, 历史, 候选-历史, 候选*历史]
        diff = candidate_expanded - history_emb
        prod = candidate_expanded * history_emb
        concat = torch.cat([candidate_expanded, history_emb, diff, prod], dim=-1)
        
        # MLP输出注意力权重
        att_weights = self.fc(concat)  # (B, seq_len, 1)
        return att_weights


class DIN(nn.Module):
    """
    DIN 模型 (简化版，适配 MovieLens-1M)
    
    特征:
      - 用户画像: user_id, gender, age, occupation
      - 历史行为: 最近交互的N个movie_id
      - 候选物品: candidate_movie_id
      - 物品侧: movie_id embedding (可扩展genre)
    
    结构:
      1. Embedding层
      2. Activation Unit 计算历史加权
      3. 拼接所有特征 -> MLP -> sigmoid
    """
    def __init__(self, n_users, n_movies, n_genders, n_ages, n_occs,
                 embed_dim=32, max_seq_len=50):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # Embedding层
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.movie_emb = nn.Embedding(n_movies, embed_dim)
        self.gender_emb = nn.Embedding(n_genders, embed_dim // 2)
        self.age_emb = nn.Embedding(n_ages, embed_dim // 2)
        self.occupation_emb = nn.Embedding(n_occs, embed_dim // 2)
        
        # Activation Unit
        self.attention = ActivationUnit(embed_dim)
        
        # MLP: 输入维度计算
        # user_emb + gender + age + occ + candidate_movie + weighted_history
        mlp_input_dim = embed_dim + (embed_dim // 2) * 3 + embed_dim * 2
        
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.01)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
    
    def forward(self, user_ids, genders, ages, occupations, 
                hist_movie_ids, hist_lens, candidate_movie_ids):
        """
        参数:
          user_ids: (B,)
          genders: (B,)
          ages: (B,)
          occupations: (B,)
          hist_movie_ids: (B, seq_len)
          hist_lens: (B,)  实际历史长度，用于mask
          candidate_movie_ids: (B,)
        输出:
          logits: (B,)
        """
        # Embedding
        user_e = self.user_emb(user_ids)                          # (B, embed_dim)
        gender_e = self.gender_emb(genders)                       # (B, embed_dim//2)
        age_e = self.age_emb(ages)                                # (B, embed_dim//2)
        occ_e = self.occupation_emb(occupations)                  # (B, embed_dim//2)
        
        candidate_e = self.movie_emb(candidate_movie_ids)         # (B, embed_dim)
        candidate_e_unsqueezed = candidate_e.unsqueeze(1)         # (B, 1, embed_dim)
        
        hist_e = self.movie_emb(hist_movie_ids)                   # (B, seq_len, embed_dim)
        
        # Attention: 计算历史物品与候选物品的相关性
        att_weights = self.attention(candidate_e_unsqueezed, hist_e)  # (B, seq_len, 1)
        
        # Mask: 对padding位置（movie_id=0）的注意力设为极小值
        mask = (hist_movie_ids != 0).float().unsqueeze(-1)        # (B, seq_len, 1)
        att_weights = att_weights * mask + (1 - mask) * (-1e9)
        att_weights = F.softmax(att_weights, dim=1)               # (B, seq_len, 1)
        
        # 加权求和得到用户兴趣向量
        user_interest = torch.sum(att_weights * hist_e, dim=1)    # (B, embed_dim)
        
        # 拼接所有特征
        concat = torch.cat([
            user_e, gender_e, age_e, occ_e,
            candidate_e, user_interest
        ], dim=-1)                                                # (B, mlp_input_dim)
        
        # MLP
        logits = self.mlp(concat).squeeze(-1)                     # (B,)
        return logits
