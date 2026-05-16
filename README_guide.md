# 手写 DIN & SASRec 完整指南

> 基于 **MovieLens-1M** 数据集，从零手写 PyTorch 实现。

---

## 一、数据结构分析

你的数据目录 `data/` 包含：

| 文件 | 格式 | 规模 | 说明 |
|------|------|------|------|
| `ratings.dat` | `UserID::MovieID::Rating::Timestamp` | 1,000,209 条 | 用户对电影的评分（1-5星） |
| `users.dat` | `UserID::Gender::Age::Occupation::Zip` | 6,040 人 | 用户画像（性别/年龄/职业） |
| `movies.dat` | `MovieID::Title::Genres` | 3,883 部 | 电影信息（类型用 `|` 分隔） |

**关键特点：**
- 时间戳存在 → 可以按时间排序构造**行为序列**
- 用户画像丰富 → DIN 可以接入 side information
- 评分范围 1-5 → 需要做**隐式反馈转换**（如 ≥4 视为正样本）

---

## 二、算法定位与适用场景

### DIN（Deep Interest Network）
- **定位**: 排序/CTR预估模型
- **核心思想**: 用户的兴趣是多样的，对于不同的候选物品，只激活历史中**相关的兴趣**
- **关键模块**: Activation Unit（候选物品与历史物品的注意力机制）
- **输入**: 用户画像 + 历史行为序列 + 候选物品
- **输出**: 点击/评分概率（sigmoid）
- **评估指标**: AUC、LogLoss、Accuracy

### SASRec（Self-Attentive Sequential Recommendation）
- **定位**: 序列推荐模型
- **核心思想**: 用 Transformer 的 Self-Attention 建模用户行为序列，预测**下一个交互物品**
- **关键模块**: Multi-Head Self-Attention + Position-wise FFN + Causal Mask
- **输入**: 用户历史物品序列
- **输出**: 下一个物品的预测分数（与所有物品做内积）
- **评估指标**: HR@K、NDCG@K

---

## 三、项目文件结构

```
.
├── data/
│   ├── movies.dat
│   ├── ratings.dat
│   └── users.dat
├── processed/              # 预处理后的数据（运行 preprocess.py 生成）
│   ├── mappings.pkl
│   ├── din_data.pkl
│   └── sasrec_data.pkl
├── checkpoints/            # 模型保存目录
├── preprocess.py           # 数据预处理
├── model_din.py            # DIN 模型实现
├── model_sasrec.py         # SASRec 模型实现
├── train_din.py            # DIN 训练脚本
├── train_sasrec.py         # SASRec 训练脚本
└── README_guide.md         # 本说明文档
```

---

## 四、运行步骤

### Step 1: 创建虚拟环境并安装依赖

```bash
python -m venv venv
source venv/Scripts/activate  # Windows
# source venv/bin/activate    # Linux/Mac

pip install torch pandas numpy scikit-learn tqdm
```

### Step 2: 数据预处理

```bash
python preprocess.py
```

输出：
- 为每个用户按时间排序构造行为序列
- 划分 Train / Val / Test（按时间顺序，每个用户最后两条分别做验证和测试）
- DIN: 构造正负样本对（1正:4负）
- SASRec: 构造滑动窗口序列样本

### Step 3: 训练 DIN

```bash
python train_din.py
```

预期结果（ embed_dim=32, 10 epochs ）：
- Val AUC: ~0.80 - 0.85
- Test AUC: ~0.80 - 0.85

### Step 4: 训练 SASRec

```bash
python train_sasrec.py
```

预期结果（ hidden_dim=64, 2 blocks, 30 epochs ）：
- HR@10: ~0.65 - 0.75
- NDCG@10: ~0.40 - 0.50

---

## 五、核心代码解析

### DIN 的 Activation Unit

```python
# 输入: 候选物品 emb + 历史物品 emb
# 拼接四种特征: [候选, 历史, 候选-历史, 候选*历史]
# 过 MLP 输出注意力权重
candidate_expanded = candidate_emb.expand(-1, history_emb.size(1), -1)
diff = candidate_expanded - history_emb
prod = candidate_expanded * history_emb
concat = torch.cat([candidate_expanded, history_emb, diff, prod], dim=-1)
att_weights = self.fc(concat)  # (B, seq_len, 1)
```

**为什么有效？** 外积 `候选*历史` 保留了元素级别的交互信息，差值保留了方向信息，这比单纯拼接更强。

### SASRec 的 Causal Mask

```python
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
# 上三角为 True（被 mask），确保位置 i 只能看到 ≤ i 的信息
```

这是序列模型的关键：预测位置 i 时，不能偷看到 i+1, i+2... 的信息。

---

## 六、扩展建议

1. **DIN 改进为 DIEN**:
   - 在 Activation Unit 之前加 GRU，建模兴趣的**演化过程**
   - 引入 Auxiliary Loss：用行为序列中第 t 步预测第 t+1 步

2. **SASRec 改进**:
   - 增加 num_blocks（如 2→4）和 num_heads（如 2→4）
   - 尝试用 **BCE Loss** 替代 BPR Loss：对序列中每个位置预测下一个物品
   - 加入时间间隔 embedding（Time Interval Aware）

3. **加入更多特征**:
   - 电影 Genre 可以用 multi-hot 向量接入 DIN
   - 时间特征（小时、星期）可以做 cyclical encoding

4. **负采样策略**:
   - 当前是均匀随机采样，可以尝试 ** popularity-based 采样** 或 **hard negative sampling**

---

## 七、常见问题

**Q: 为什么 DIN 的 AUC 不高？**
- MovieLens 是评分数据（1-5），DIN 更适合 CTR（0/1）场景。这里把评分转为隐式反馈会损失信息。可以尝试用回归输出预测评分。

**Q: SASRec 训练很慢？**
- 全量评估（predict所有物品）非常慢。代码中已改为采样100个负样本评估。如需更准，可增加采样数或定期全量评估。

**Q: 为什么不用官方 MovieLens 划分？**
- 序列模型必须**按时间划分**，随机划分会泄露未来信息。本代码严格按时间顺序划分。
