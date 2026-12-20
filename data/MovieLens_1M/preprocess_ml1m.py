# -*- coding: UTF-8 -*-
"""MovieLens-1M 预处理（Top-k 推荐任务）

流程与 ReChorus 官方 notebook (data/MovieLens_1M/MovieLens-1M.ipynb) 保持一致：
1. 读取 ratings.dat，评分 >= 4 视为正反馈；
2. 迭代式 5-core 过滤（用户/物品正反馈数均不少于 5）；
3. 按全局时间（天）以 8:1:1 划分训练/验证/测试；
4. 过滤验证/测试中未在训练集出现的用户与物品；
5. 以全部交互重新编号 user_id / item_id（从 1 开始）；
6. 为验证/测试集采样 99 个负样本（排除用户已交互物品）。

用法（在任意目录执行）：
    python preprocess_ml1m.py
"""
import os
import io
import zipfile
import argparse
import numpy as np
import pandas as pd


def read_ratings(raw_dir):
    ratings_path = os.path.join(raw_dir, 'ml-1m', 'ratings.dat')
    if not os.path.exists(ratings_path):
        zip_path = os.path.join(raw_dir, 'ml-1m.zip')
        if not os.path.exists(zip_path):
            raise FileNotFoundError('请将 ml-1m.zip 放到 {} 下'.format(raw_dir))
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir)
    rows = []
    with io.open(ratings_path, 'r', encoding='latin-1') as f:
        for line in f:
            uid, iid, rating, ts = line.strip().split('::')
            rows.append((uid, iid, float(rating), int(ts)))
    return pd.DataFrame(rows, columns=['uid', 'iid', 'rating', 'time'])


def five_core(df):
    """迭代 5-core，返回过滤后的正反馈交互。"""
    pos = df[df.rating >= 4].copy()
    while True:
        u_cnt = pos.groupby('uid').size()
        i_cnt = pos.groupby('iid').size()
        u_keep = set(u_cnt[u_cnt >= 5].index)
        i_keep = set(i_cnt[i_cnt >= 5].index)
        filtered = pos[pos.uid.isin(u_keep) & pos.iid.isin(i_keep)]
        if len(filtered) == len(pos):
            return filtered
        pos = filtered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw'))
    parser.add_argument('--out_dir', type=str, default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()

    df = read_ratings(args.raw_dir)
    pos = five_core(df)
    print('5-core positive interactions: {}'.format(len(pos)))

    pos['date'] = pd.to_datetime(pos['time'], unit='s').dt.date
    min_date = pos['date'].min()
    pos['day'] = pos['date'].apply(lambda x: (x - min_date).days)

    split1 = int(pos['day'].max() * 0.8)
    split2 = int(pos['day'].max() * 0.9)
    train = pos[pos.day <= split1].copy()
    val = pos[(pos.day > split1) & (pos.day <= split2)].copy()
    test = pos[pos.day > split2].copy()

    train_u, train_i = set(train.uid), set(train.iid)
    val = val[val.uid.isin(train_u) & val.iid.isin(train_i)].copy()
    test = test[test.uid.isin(train_u) & test.iid.isin(train_i)].copy()

    raw_all = pd.concat([train, val, test])
    user2id = {u: i + 1 for i, u in enumerate(sorted(raw_all.uid.unique()))}
    item2id = {v: i + 1 for i, v in enumerate(sorted(raw_all.iid.unique()))}
    for part in (train, val, test):
        part['user_id'] = part.uid.map(user2id)
        part['item_id'] = part.iid.map(item2id)
    all_df = pd.concat([train, val, test])

    all_items = sorted(item2id.values())
    clicked = {u: set(g.item_id) for u, g in all_df.groupby('user_id')}

    def sample_neg(part, seed, num=99):
        rng = np.random.RandomState(seed)
        neg = np.empty((len(part), num), dtype=np.int64)
        item_arr = np.array(all_items)
        for r, u in enumerate(part.user_id.values):
            chosen = set()
            while len(chosen) < num:
                cand = int(rng.choice(item_arr))
                if cand not in clicked[u] and cand not in chosen:
                    chosen.add(cand)
            neg[r] = sorted(chosen)
        return neg.tolist()

    val['neg_items'] = sample_neg(val, seed=1)
    test['neg_items'] = sample_neg(test, seed=2)

    for part in (train, val, test):
        part.sort_values(by=['user_id', 'time'], inplace=True)

    os.makedirs(args.out_dir, exist_ok=True)
    train[['user_id', 'item_id', 'time']].to_csv(os.path.join(args.out_dir, 'train.csv'), sep='\t', index=False)
    val[['user_id', 'item_id', 'time', 'neg_items']].to_csv(os.path.join(args.out_dir, 'dev.csv'), sep='\t', index=False)
    test[['user_id', 'item_id', 'time', 'neg_items']].to_csv(os.path.join(args.out_dir, 'test.csv'), sep='\t', index=False)

    print('train: {} rows, {} users, {} items'.format(len(train), train.user_id.nunique(), train.item_id.nunique()))
    print('dev:   {} rows'.format(len(val)))
    print('test:  {} rows'.format(len(test)))


if __name__ == '__main__':
    main()
