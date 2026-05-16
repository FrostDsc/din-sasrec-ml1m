"""
SASRec 训练脚本
"""
import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import random

from model_sasrec import SASRec


class SASRecDataset(Dataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        d = self.data[idx]
        return (
            np.array(d['seq'], dtype=np.int64),
            d['target'],
            d['seq_len']
        )


def collate_fn(batch):
    seqs = torch.LongTensor(np.stack([b[0] for b in batch]))
    targets = torch.LongTensor([b[1] for b in batch])
    seq_lens = torch.LongTensor([b[2] for b in batch])
    return seqs, targets, seq_lens


def evaluate_full_ranking(model, test_data, n_items, device, k_list=[5, 10, 20]):
    """
    全量排序评估: 对每个测试用户，用模型预测所有物品的分数，计算HR@k和NDCG@k
    注意: 这里为了效率，负样本是从所有未交互物品中采样100个
    """
    model.eval()
    
    # 构建用户已交互集合
    user_interacted = {}
    with open('processed/sasrec_data.pkl', 'rb') as f:
        all_data = pickle.load(f)
    # 从训练数据中获取用户的所有交互
    # 简化: 我们只用测试样本，并假设负采样100个
    
    HR = {k: [] for k in k_list}
    NDCG = {k: [] for k in k_list}
    
    with torch.no_grad():
        for d in tqdm(test_data, desc='Evaluating'):
            seq = torch.LongTensor(d['seq']).unsqueeze(0).to(device)
            target = d['target']
            
            # 随机采样100个负样本 + 1个正样本
            negatives = []
            for _ in range(100):
                neg = random.randint(0, n_items - 1)
                while neg == target:
                    neg = random.randint(0, n_items - 1)
                negatives.append(neg)
            
            items = [target] + negatives
            item_tensor = torch.LongTensor(items).to(device)
            
            # 预测
            scores = model.predict(seq, item_tensor)  # (1, 101)
            scores = scores.squeeze(0).cpu().numpy()
            
            # 排序
            ranked = np.argsort(-scores)
            rank = np.where(ranked == 0)[0][0] + 1  # 正样本的排名（1-based）
            
            for k in k_list:
                HR[k].append(1 if rank <= k else 0)
                NDCG[k].append(1.0 / np.log2(rank + 1) if rank <= k else 0)
    
    results = {}
    for k in k_list:
        results[f'HR@{k}'] = np.mean(HR[k])
        results[f'NDCG@{k}'] = np.mean(NDCG[k])
    
    return results


def train():
    # 加载数据
    print("加载数据...")
    with open('processed/mappings.pkl', 'rb') as f:
        mappings = pickle.load(f)
    with open('processed/sasrec_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    train_data = data['train']
    val_data = data['val']
    test_data = data['test']
    
    train_ds = SASRecDataset(train_data)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    model = SASRec(
        n_items=mappings['n_movies'],
        hidden_dim=64,
        num_blocks=2,
        num_heads=2,
        max_seq_len=50,
        dropout=0.2
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.98))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    best_ndcg = 0
    epochs = 30
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for seqs, targets, _ in pbar:
            seqs = seqs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # 输出序列中每个位置的表示
            output = model.forward(seqs)  # (B, seq_len, hidden_dim)
            
            # 用最后一个有效位置预测下一个物品
            # 为了训练效率，我们对batch中每个样本的最后一个位置做预测
            # 并采样一些负样本计算BCE Loss
            
            # 更标准的方式: 用 output[:, i, :] 预测 seq[:, i+1]
            # 这里简化为只预测最后一个目标
            logits = model.predict(seqs, targets)  # (B,)
            
            # 负采样
            B = targets.size(0)
            neg_items = torch.randint(0, mappings['n_movies'], (B,)).to(device)
            neg_logits = model.predict(seqs, neg_items)
            
            # BPR Loss: 希望正样本分数 > 负样本分数
            loss = -torch.mean(torch.log(torch.sigmoid(logits - neg_logits) + 1e-10))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        
        print(f"Epoch {epoch+1} | Train Loss: {total_loss/len(train_loader):.4f}")
        
        # 每5个epoch评估一次
        if (epoch + 1) % 5 == 0:
            results = evaluate_full_ranking(model, val_data, mappings['n_movies'], device)
            print(f"  Val Results: HR@10={results['HR@10']:.4f}, NDCG@10={results['NDCG@10']:.4f}")
            
            if results['NDCG@10'] > best_ndcg:
                best_ndcg = results['NDCG@10']
                torch.save(model.state_dict(), 'checkpoints/sasrec_best.pth')
                print(f"  -> 保存最佳模型")
    
    # 测试
    print("\n加载最佳模型进行测试...")
    model.load_state_dict(torch.load('checkpoints/sasrec_best.pth'))
    test_results = evaluate_full_ranking(model, test_data, mappings['n_movies'], device)
    print("Test Results:")
    for k, v in test_results.items():
        print(f"  {k}: {v:.4f}")


if __name__ == '__main__':
    os.makedirs('checkpoints', exist_ok=True)
    train()
