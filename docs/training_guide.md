# 训练脚本详解

## DIN 训练

### Dataset

```python
class DINDataset(Dataset):
    def __getitem__(self, idx):
        d = self.data[idx]
        return (
            d['user_id'], d['gender'], d['age'], d['occupation'],
            np.array(d['hist_movie_ids'], dtype=np.int64),
            d['hist_len'], d['candidate_movie_id'], d['label']
        )
```

`__getitem__` 返回一条样本的 8 个字段，`collate_fn` 把 256 条纵向堆叠成 batch。

### Loss: BCEWithLogitsLoss

```python
criterion = nn.BCEWithLogitsLoss()
# 等价于: sigmoid + BCE，但数值更稳定
```

Loss 值的含义：
- 0.69 → 完全随机
- 0.40 → 学到一些规律
- 0.20 → 预测很准

### 训练循环（5步标准流程）

```python
for batch in train_loader:
    optimizer.zero_grad()        # 1. 清空旧梯度
    logits = model(*batch[:-1])  # 2. 前向传播
    loss = criterion(logits, labels)  # 3. 计算 loss
    loss.backward()              # 4. 反向传播算梯度
    optimizer.step()             # 5. 更新参数
```

### 评估指标

| 指标 | 含义 | 范围 |
|------|------|------|
| AUC | 正样本分数 > 负样本分数的概率 | 0.5~1.0 |
| Accuracy | 预测正确的比例 | 0~1 |
| LogLoss | BCE Loss | 越低越好 |

---

## SASRec 训练

### Dataset

```python
class SASRecDataset(Dataset):
    def __getitem__(self, idx):
        d = self.data[idx]
        return (
            np.array(d['seq'], dtype=np.int64),   # (50,)
            d['target'],                           # 目标物品
            d['seq_len']                           # 实际长度
        )
```

### Loss: BPR Loss

```python
loss = -torch.mean(
    torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-10)
)
```

核心：正样本分数 > 负样本分数。

### 评估: HR@K / NDCG@K

| 指标 | 计算方式 | 特点 |
|------|---------|------|
| HR@K | 前K有命中=1，否则=0 | 二值，简单粗暴 |
| NDCG@K | 1/log2(rank+1) | 排名越靠前分越高，更精细 |

---

## DIN vs SASRec 训练对比

| 维度 | DIN | SASRec |
|------|-----|--------|
| Batch Size | 256 | 128 |
| Epochs | 10 | 30 |
| Loss | BCEWithLogitsLoss | BPR Loss |
| 负样本 | 显式构造 (1:4) | 随机采样 (1:1) |
| 评估指标 | AUC / Acc / LogLoss | HR@K / NDCG@K |
| 学习率调度 | 每 3 epoch ×0.5 | 每 15 epoch ×0.5 |

---

## 关键代码细节

### `model.eval()` + `torch.no_grad()`

评估时必须用：
- `model.eval()`：关闭 Dropout
- `torch.no_grad()`：不计算梯度，节省内存

### `optimizer.zero_grad()`

PyTorch 梯度默认累加。不清零会导致梯度混在一起，模型学歪。

### `unsqueeze(0)`

单条数据 `(50,)` 需要变成 `(1, 50)` 才能输入模型，相当于"只有 1 个样本的 batch"。
