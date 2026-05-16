"""
DIN 训练脚本
"""
import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from model_din import DIN


class DINDataset(Dataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        d = self.data[idx]
        return (
            d['user_id'],
            d['gender'],
            d['age'],
            d['occupation'],
            np.array(d['hist_movie_ids'], dtype=np.int64),
            d['hist_len'],
            d['candidate_movie_id'],
            d['label']
        )


def collate_fn(batch):
    user_ids = torch.LongTensor([b[0] for b in batch])
    genders = torch.LongTensor([b[1] for b in batch])
    ages = torch.LongTensor([b[2] for b in batch])
    occupations = torch.LongTensor([b[3] for b in batch])
    hist_movie_ids = torch.LongTensor(np.stack([b[4] for b in batch]))
    hist_lens = torch.LongTensor([b[5] for b in batch])
    candidates = torch.LongTensor([b[6] for b in batch])
    labels = torch.FloatTensor([b[7] for b in batch])
    return user_ids, genders, ages, occupations, hist_movie_ids, hist_lens, candidates, labels


def evaluate(model, data_loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in data_loader:
            batch = [x.to(device) for x in batch]
            logits = model(*batch[:-1])
            probs = torch.sigmoid(logits)
            preds.extend(probs.cpu().numpy())
            labels.extend(batch[-1].cpu().numpy())
    
    preds = np.array(preds)
    labels = np.array(labels)
    
    # AUC
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(labels, preds)
    except:
        auc = 0.5
    
    # 准确率
    acc = ((preds > 0.5).astype(float) == labels).mean()
    
    # LogLoss
    eps = 1e-7
    logloss = -(labels * np.log(preds + eps) + (1 - labels) * np.log(1 - preds + eps)).mean()
    
    return auc, acc, logloss


def train():
    # 加载数据
    print("加载数据...")
    with open('processed/mappings.pkl', 'rb') as f:
        mappings = pickle.load(f)
    with open('processed/din_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    train_data = data['train']
    val_data = data['val']
    test_data = data['test']
    
    # 构建DataLoader
    train_ds = DINDataset(train_data)
    val_ds = DINDataset(val_data)
    test_ds = DINDataset(test_data)
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=collate_fn)
    
    # 模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    model = DIN(
        n_users=mappings['n_users'],
        n_movies=mappings['n_movies'],
        n_genders=mappings['n_genders'],
        n_ages=mappings['n_ages'],
        n_occs=mappings['n_occs'],
        embed_dim=32,
        max_seq_len=50
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    # 训练
    best_auc = 0
    epochs = 10
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch in pbar:
            batch = [x.to(device) for x in batch]
            labels = batch[-1]
            
            optimizer.zero_grad()
            logits = model(*batch[:-1])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        
        # 验证
        val_auc, val_acc, val_logloss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1} | Train Loss: {total_loss/len(train_loader):.4f} | "
              f"Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f} | Val LogLoss: {val_logloss:.4f}")
        
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), 'checkpoints/din_best.pth')
            print(f"  -> 保存最佳模型 (AUC={best_auc:.4f})")
    
    # 测试
    print("\n加载最佳模型进行测试...")
    model.load_state_dict(torch.load('checkpoints/din_best.pth'))
    test_auc, test_acc, test_logloss = evaluate(model, test_loader, device)
    print(f"Test AUC: {test_auc:.4f} | Test Acc: {test_acc:.4f} | Test LogLoss: {test_logloss:.4f}")


if __name__ == '__main__':
    os.makedirs('checkpoints', exist_ok=True)
    train()
