# SASRec 结构图

## 整体架构

```
输入: item_seq (B, 50)
    │
    ├──→ Item Embedding (3707, 64) ──┐
    │       (B, 50, 64)               │
    │                                 │
    └──→ Positional Embedding (50, 64)│
            (B, 50, 64)               │
                    │                 │
                    ▼                 │
              seq = item_e + pos_e    │
              (B, 50, 64)             │
                    │                 │
    ┌───────────────┴───────────────┐ │
    │                               │ │
    ▼                               ▼ │
┌──────────┐              ┌──────────────┐
│ Causal   │              │ Key Padding  │
│ Mask     │              │ Mask         │
│ (50, 50) │              │ (B, 50)      │
│          │              │              │
│ 上三角   │              │ padding位置  │
│ = True   │              │ = True       │
│ (屏蔽未来)│              │ (屏蔽padding)│
└──────────┘              └──────────────┘

Transformer Block × 2:
    │
    ▼
┌─────────────────────────────────────────┐
│  LayerNorm                              │
│  Multi-Head Self-Attention (num_heads=2)│
│  + Residual                             │
│  ─────────────────                      │
│  LayerNorm                              │
│  PointWise FFN (64→256→64)              │
│  + Residual                             │
└─────────────────────────────────────────┘
    │
    ▼
output (B, 50, 64)
    │
    ├──→ final_repr = output[:, -1, :]  (B, 64)
    │
    └──→ predict:
         • 全量排序: final_repr @ all_item_emb.T  → (B, 3706)
         • 指定目标: sum(final_repr * target_emb)  → (B,)
```

## 两种 Mask 的区别

| Mask | Shape | 作用 | 屏蔽谁 |
|------|-------|------|--------|
| **Causal Mask** | (50, 50) | 防止看到未来 | 位置 i 只能看到 ≤ i |
| **Key Padding Mask** | (B, 50) | 忽略 padding | movie_id = 0 的位置 |

## 为什么 SASRec 没有 user_emb？

用户的身份已经隐含在历史序列中。
`[2969, 1178, 1574]` 这个序列本身就代表"用户0是谁"。
Self-Attention 能自动捕捉"看了2969的人接下来会看1178"这种模式。

## 参数量分布

| 模块 | 参数量 | 占比 |
|------|--------|------|
| item_emb | 237,248 | 69.7% |
| pos_emb | 3,200 | 0.9% |
| attention_layers | 33,280 | 9.8% |
| ffn_layers | 66,176 | 19.4% |
| norm_layers | 512 | 0.2% |
| **总计** | **340,416** | 100% |
