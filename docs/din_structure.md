# DIN 结构图

## 整体架构

```
输入特征 (Batch=B)
├── user_id (B,) ──→ Embedding(6040, 32) ───────┐
├── gender (B,) ───→ Embedding(2, 16) ──────────┤
├── age (B,) ──────→ Embedding(7, 16) ──────────┤ → Concat (B, 144)
├── occupation (B,) → Embedding(21, 16) ────────┤
├── candidate_id (B,) → Embedding(3706, 32) ────┤
│
└── hist_movie_ids (B, 50) ──→ Embedding(3706, 32) ───┐
                                    │                   │
                                    ▼                   │
                            ┌──────────────┐            │
                            │  Activation  │◄── candidate_emb
                            │    Unit      │   (B, 1, 32)
                            │              │
                            │ [cand, hist, │
                            │  cand-hist,  │
                            │  cand*hist]  │
                            │  → (B,50,128)│
                            │              │
                            │ MLP: 128→64→1│
                            │              │
                            │ att_weights  │
                            │  (B, 50, 1)  │
                            └──────┬───────┘
                                   │
                                   ▼
                            ┌──────────────┐
                            │ Mask+Softmax │
                            │  (padding→0) │
                            └──────┬───────┘
                                   │
                                   ▼
                            ┌──────────────┐
                            │ Weighted Sum │
                            │ user_interest│
                            │   (B, 32)    │
                            └──────────────┘
                                   │
                                   └───────────────────┘
                                                       │
                                                       ▼
                                              ┌────────────────┐
                                              │  Concat (B,144)│
                                              │                │
                                              │ MLP: 144→256   │
                                              │      → 128     │
                                              │      → 64      │
                                              │      → 1       │
                                              │                │
                                              │  logits (B,)   │
                                              └────────────────┘
```

## 与传统模型的区别

| | 传统模型 | DIN |
|---|---|---|
| 历史处理 | Mean/Sum Pooling | Activation Unit |
| 兴趣表达 | 静态（所有历史平均） | 动态（与候选相关） |
| 核心创新 | 无 | 候选-历史注意力机制 |

## Activation Unit 内部

```python
# 4 种特征拼接
diff = candidate - history       # 方向信息
prod = candidate * history       # 交互信息
concat = [candidate, history, diff, prod]  # 128 维

# MLP 输出注意力权重
att_weights = MLP(concat)  # (B, 50, 1)
```

## 参数量分布

| 模块 | 参数量 | 占比 |
|------|--------|------|
| user_emb | 193,280 | 46.5% |
| movie_emb | 118,592 | 28.5% |
| Activation Unit | 24,833 | 6.0% |
| MLP | 78,337 | 18.8% |
| 其他 | 480 | 0.1% |
| **总计** | **415,522** | 100% |
