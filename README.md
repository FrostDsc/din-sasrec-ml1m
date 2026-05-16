# 手写 DIN & SASRec（MovieLens-1M）

从零手写 **DIN**（Deep Interest Network）和 **SASRec**（Self-Attentive Sequential Recommendation）两个经典推荐排序模型，基于 MovieLens-1M 数据集。

> 适合推荐算法初学者入门，代码注释详尽，包含完整的数据预处理、模型实现、训练与评估流程。

---

## 项目结构

```
.
├── data/                    # MovieLens-1M 原始数据
│   ├── movies.dat
│   ├── ratings.dat
│   └── users.dat
├── model_din.py             # DIN 模型实现
├── model_sasrec.py          # SASRec 模型实现
├── preprocess.py            # 数据预处理
├── train_din.py             # DIN 训练脚本
├── train_sasrec.py          # SASRec 训练脚本
├── README.md                # 本文件
└── .gitignore
```

---

## 环境要求

```bash
Python >= 3.9
PyTorch >= 2.0
pandas, numpy, scikit-learn, tqdm
```

创建虚拟环境并安装依赖：

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# source venv/Scripts/activate  # Windows

pip install torch pandas numpy scikit-learn tqdm
```

---

## 快速开始

### Step 1: 数据预处理

```bash
python preprocess.py
```

输出到 `processed/` 目录：
- `mappings.pkl` — ID 映射字典
- `din_data.pkl` — DIN 训练/验证/测试数据
- `sasrec_data.pkl` — SASRec 训练/验证/测试数据

### Step 2: 训练 DIN

```bash
python train_din.py
```

预期结果（`embed_dim=32`，10 epochs）：
- Val AUC: ~0.80
- Test AUC: ~0.80

### Step 3: 训练 SASRec

```bash
python train_sasrec.py
```

预期结果（`hidden_dim=64`，2 blocks，30 epochs）：
- HR@10: ~0.65
- NDCG@10: ~0.45

---

## 算法对比

| 维度 | DIN | SASRec |
|------|-----|--------|
| **定位** | 排序/CTR 预估 | 序列推荐 |
| **核心思想** | 动态兴趣：候选物品激活相关历史 | Self-Attention 预测下一个物品 |
| **输入** | 用户画像 + 历史序列 + 候选物品 | 仅历史物品序列 |
| **输出** | 点击概率 `(B,)` | 所有物品分数 `(B, 3706)` |
| **Loss** | BCEWithLogitsLoss | BPR Loss |
| **评估指标** | AUC / LogLoss | HR@K / NDCG@K |
| **关键模块** | Activation Unit（注意力） | Transformer Encoder + Causal Mask |

---

## 核心代码速览

### DIN: Activation Unit

```python
# 拼接 4 种特征：[候选, 历史, 候选-历史, 候选*历史]
diff = candidate_expanded - history_emb
prod = candidate_expanded * history_emb
concat = torch.cat([candidate_expanded, history_emb, diff, prod], dim=-1)
att_weights = self.fc(concat)  # (B, seq_len, 1)
```

### SASRec: Causal Mask

```python
# 上三角为 True，位置 i 只能看到 ≤ i 的信息
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
```

---

## 扩展建议

- **DIN → DIEN**：在 Activation Unit 前加 GRU，建模兴趣演化
- **SASRec 更深**：增加 `num_blocks`（2→4）和 `num_heads`（2→4）
- **加入 Genre**：用 multi-hot 向量接入 DIN 的物品侧特征
- **改进负采样**：尝试 popularity-based 或 hard negative sampling

---

## 参考论文

- DIN: [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978) (Alibaba, 2018)
- SASRec: [Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781) (2018)

---

## License

仅供学习研究使用。
