"""
MovieLens-1M 数据预处理 (优化版)
为 DIN 和 SASRec 生成训练/验证/测试数据
"""
import pandas as pd
import numpy as np
import pickle
import os


def load_data(data_dir='data'):
    ratings = pd.read_csv(
        os.path.join(data_dir, 'ratings.dat'),
        sep='::', engine='python',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        encoding='latin-1'
    )
    users = pd.read_csv(
        os.path.join(data_dir, 'users.dat'),
        sep='::', engine='python',
        names=['user_id', 'gender', 'age', 'occupation', 'zip'],
        encoding='latin-1'
    )
    movies = pd.read_csv(
        os.path.join(data_dir, 'movies.dat'),
        sep='::', engine='python',
        names=['movie_id', 'title', 'genres'],
        encoding='latin-1'
    )
    return ratings, users, movies


def build_id_mappings(ratings, users, movies):
    unique_users = sorted(ratings['user_id'].unique())
    user2id = {u: i for i, u in enumerate(unique_users)}
    unique_movies = sorted(ratings['movie_id'].unique())
    movie2id = {m: i for i, m in enumerate(unique_movies)}
    age2id = {a: i for i, a in enumerate(sorted(users['age'].unique()))}
    return {
        'user2id': user2id, 'id2user': {i: u for u, i in user2id.items()},
        'movie2id': movie2id, 'id2movie': {i: m for m, i in movie2id.items()},
        'age2id': age2id,
        'n_users': len(user2id), 'n_movies': len(movie2id),
        'n_genders': 2, 'n_ages': len(age2id), 'n_occs': users['occupation'].nunique()
    }


def build_din_data_vectorized(ratings, users, mappings, max_seq_len=50, neg_samples=4, seed=42):
    """向量化构建 DIN 数据"""
    np.random.seed(seed)
    ratings = ratings.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    ratings['uid'] = ratings['user_id'].map(mappings['user2id'])
    ratings['mid'] = ratings['movie_id'].map(mappings['movie2id'])
    
    # 用户画像
    users = users.copy()
    users['uid'] = users['user_id'].map(mappings['user2id'])
    users['gender_id'] = (users['gender'] == 'F').astype(int)
    users['age_id'] = users['age'].map(mappings['age2id'])
    user_profiles = users.set_index('uid')[['gender_id', 'age_id', 'occupation']].to_dict('index')
    
    n_movies = mappings['n_movies']
    
    # 按用户分组，获取交互序列
    grouped = ratings.groupby('uid')['mid'].apply(list)
    grouped_ratings = ratings.groupby('uid')['rating'].apply(list)
    
    train_data, val_data, test_data = [], [], []
    
    for uid, hist in grouped.items():
        if len(hist) < 3:
            continue
        
        profile = user_profiles.get(uid, {'gender_id': 0, 'age': 25, 'occupation': 0})
        
        # 划分
        test_mid = hist[-1]
        val_mid = hist[-2]
        train_hist = hist[:-2]
        
        # 用户所有交互的电影集合（用于负采样过滤）
        interacted = set(hist)
        
        # 验证和测试样本（1个正样本 + 99个负样本，共100个候选）
        for target_mid, target_list in [(val_mid, val_data), (test_mid, test_data)]:
            hist_before = hist[:hist.index(target_mid)]
            hist_movies = hist_before[-max_seq_len:]
            hist_len = len(hist_movies)
            hist_padded = [0] * (max_seq_len - hist_len) + hist_movies
            
            # 正样本
            target_list.append({
                'user_id': uid,
                'gender': profile['gender_id'],
                'age': profile['age_id'],
                'occupation': profile['occupation'],
                'hist_movie_ids': hist_padded,
                'hist_len': hist_len,
                'candidate_movie_id': target_mid,
                'label': 1
            })
            
            # 负采样99个
            for _ in range(99):
                neg_mid = np.random.randint(n_movies)
                while neg_mid in interacted:
                    neg_mid = np.random.randint(n_movies)
                target_list.append({
                    'user_id': uid,
                    'gender': profile['gender_id'],
                    'age': profile['age_id'],
                    'occupation': profile['occupation'],
                    'hist_movie_ids': hist_padded,
                    'hist_len': hist_len,
                    'candidate_movie_id': neg_mid,
                    'label': 0
                })
        
        # 训练样本：对每个训练位置构造正样本+负样本
        for i in range(len(train_hist)):
            hist_before = train_hist[:i]
            hist_movies = hist_before[-max_seq_len:]
            hist_len = len(hist_movies)
            hist_padded = [0] * (max_seq_len - hist_len) + hist_movies
            pos_mid = train_hist[i]
            
            # 正样本
            train_data.append({
                'user_id': uid,
                'gender': profile['gender_id'],
                'age': profile['age_id'],
                'occupation': profile['occupation'],
                'hist_movie_ids': hist_padded,
                'hist_len': hist_len,
                'candidate_movie_id': pos_mid,
                'label': 1
            })
            
            # 负采样
            for _ in range(neg_samples):
                neg_mid = np.random.randint(n_movies)
                while neg_mid in interacted:
                    neg_mid = np.random.randint(n_movies)
                train_data.append({
                    'user_id': uid,
                    'gender': profile['gender_id'],
                    'age': profile['age_id'],
                    'occupation': profile['occupation'],
                    'hist_movie_ids': hist_padded,
                    'hist_len': hist_len,
                    'candidate_movie_id': neg_mid,
                    'label': 0
                })
    
    return train_data, val_data, test_data


def build_sasrec_data_vectorized(ratings, mappings, max_seq_len=50):
    """向量化构建 SASRec 数据"""
    ratings = ratings.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
    ratings['uid'] = ratings['user_id'].map(mappings['user2id'])
    ratings['mid'] = ratings['movie_id'].map(mappings['movie2id'])
    
    grouped = ratings.groupby('uid')['mid'].apply(list)
    
    train_seqs, val_seqs, test_seqs = [], [], []
    
    for uid, hist in grouped.items():
        if len(hist) < 3:
            continue
        
        # 测试
        test_seq = hist[-max_seq_len-1:-1]
        test_seq_padded = [0] * (max_seq_len - len(test_seq)) + test_seq
        test_seqs.append({
            'user_id': uid,
            'seq': test_seq_padded,
            'target': hist[-1],
            'seq_len': len(test_seq)
        })
        
        # 验证
        val_seq = hist[-max_seq_len-2:-2]
        val_seq_padded = [0] * (max_seq_len - len(val_seq)) + val_seq
        val_seqs.append({
            'user_id': uid,
            'seq': val_seq_padded,
            'target': hist[-2],
            'seq_len': len(val_seq)
        })
        
        # 训练：滑动窗口
        for i in range(1, len(hist) - 1):
            seq = hist[max(0, i - max_seq_len):i]
            target = hist[i]
            seq_padded = [0] * (max_seq_len - len(seq)) + seq
            train_seqs.append({
                'user_id': uid,
                'seq': seq_padded,
                'target': target,
                'seq_len': len(seq)
            })
    
    return train_seqs, val_seqs, test_seqs


def main():
    print("[1/4] 加载原始数据...")
    ratings, users, movies = load_data()
    print(f"    评分: {len(ratings)}, 用户: {len(users)}, 电影: {len(movies)}")
    
    print("[2/4] 构建ID映射...")
    mappings = build_id_mappings(ratings, users, movies)
    print(f"    用户: {mappings['n_users']}, 电影: {mappings['n_movies']}")
    
    print("[3/4] 构建 DIN 数据...")
    din_train, din_val, din_test = build_din_data_vectorized(
        ratings, users, mappings, max_seq_len=50, neg_samples=4
    )
    print(f"    训练: {len(din_train)}, 验证: {len(din_val)}, 测试: {len(din_test)}")
    
    print("[4/4] 构建 SASRec 数据...")
    sasrec_train, sasrec_val, sasrec_test = build_sasrec_data_vectorized(
        ratings, mappings, max_seq_len=50
    )
    print(f"    训练: {len(sasrec_train)}, 验证: {len(sasrec_val)}, 测试: {len(sasrec_test)}")
    
    # 保存
    os.makedirs('processed', exist_ok=True)
    with open('processed/mappings.pkl', 'wb') as f:
        pickle.dump(mappings, f)
    with open('processed/din_data.pkl', 'wb') as f:
        pickle.dump({'train': din_train, 'val': din_val, 'test': din_test}, f)
    with open('processed/sasrec_data.pkl', 'wb') as f:
        pickle.dump({'train': sasrec_train, 'val': sasrec_val, 'test': sasrec_test}, f)
    
    print("\n所有数据已保存到 processed/ 目录")
    print("运行: python train_din.py  或  python train_sasrec.py")


if __name__ == '__main__':
    main()
