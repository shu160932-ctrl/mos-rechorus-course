# -*- coding: UTF-8 -*-
"""会话跳跃（session hopping）现象分析

复现 MoS 论文 Figure 2 的核心观察：
用户相邻交互的物品往往不属于同一主题（会话跳跃），且用户历史中同时存在多个主题。

做法：
1. 用滑动窗口内的物品共现构造 PPMI 矩阵，再做截断 SVD 得到物品语义向量；
2. 统计相邻物品对的余弦相似度，与随机物品对对比；
3. 绘制某个用户的物品相似度热力图，观察块状结构（多主题）与跨块跳跃。
"""

import os
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']


def load_sequences(data_dir):
	seqs = []
	for name in ['train.csv', 'dev.csv', 'test.csv']:
		path = os.path.join(data_dir, name)
		if not os.path.exists(path):
			continue
		df = pd.read_csv(path, sep='\t', usecols=['user_id', 'item_id', 'time'])
		seqs.append(df)
	df = pd.concat(seqs).sort_values(['user_id', 'time'])
	return [g.item_id.values for _, g in df.groupby('user_id')]


def cooccurrence_embeddings(seqs, n_items, dim=64, window=5):
	rows, cols, vals = [], [], []
	counts = defaultdict(float)
	for seq in seqs:
		n = len(seq)
		for i in range(n):
			for j in range(i + 1, min(i + window, n)):
				a, b = seq[i], seq[j]
				if a != b:
					counts[(a, b)] += 1.0
					counts[(b, a)] += 1.0
	if not counts:
		raise ValueError('no co-occurrence pairs')
	pairs = np.array(list(counts.keys()))
	vals = np.array(list(counts.values()))
	mat = np.zeros((n_items + 1, n_items + 1), dtype=np.float32)
	mat[pairs[:, 0], pairs[:, 1]] = vals
	total = mat.sum()
	row_sum = mat.sum(axis=1, keepdims=True) + 1e-8
	col_sum = mat.sum(axis=0, keepdims=True) + 1e-8
	pmi = np.log(mat * total / (row_sum * col_sum) + 1e-12)
	ppmi = np.maximum(pmi, 0)
	svd = TruncatedSVD(n_components=dim, random_state=0)
	emb = svd.fit_transform(ppmi)
	return normalize(emb)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data_root', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'data'))
	parser.add_argument('--out_dir', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'report', 'figures'))
	args = parser.parse_args()
	os.makedirs(args.out_dir, exist_ok=True)

	datasets = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']
	stats = {}
	results = {}
	for ds in datasets:
		data_dir = os.path.join(args.data_root, ds)
		train = pd.read_csv(os.path.join(data_dir, 'train.csv'), sep='\t')
		dev = pd.read_csv(os.path.join(data_dir, 'dev.csv'), sep='\t')
		test = pd.read_csv(os.path.join(data_dir, 'test.csv'), sep='\t')
		seqs = load_sequences(data_dir)
		n_users = len(seqs)
		n_items = int(train.item_id.max())
		lens = np.array([len(s) for s in seqs])
		stats[ds] = dict(users=n_users, items=n_items, inter=len(train) + len(dev) + len(test),
						 avg_len=lens.mean(), median_len=np.median(lens), sparsity=1 - (len(train) + len(dev) + len(test)) / (n_users * n_items))

		emb = cooccurrence_embeddings(seqs, n_items)
		# 相邻物品相似度
		adj_sims = []
		for seq in seqs:
			if len(seq) < 2:
				continue
			v = emb[seq]
			adj_sims.extend(np.sum(v[1:] * v[:-1], axis=1).tolist())
		rng = np.random.RandomState(0)
		n_sample = 20000
		rand_a = rng.randint(1, n_items + 1, n_sample)
		rand_b = rng.randint(1, n_items + 1, n_sample)
		rand_sims = np.sum(emb[rand_a] * emb[rand_b], axis=1)
		results[ds] = dict(adj=np.array(adj_sims), rand=rand_sims, emb=emb, seqs=seqs)

	# ---------------- 图 1：相邻 vs 随机相似度分布 ----------------
	fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=160)
	bins = np.linspace(-0.05, 1.0, 45)
	for ax, ds, title in zip(axes, datasets, ['Amazon (Grocery & Gourmet)', 'MovieLens-1M']):
		r = results[ds]
		ax.hist(r['rand'], bins=bins, density=True, alpha=0.55, color=COLORS[3], label='随机物品对')
		ax.hist(r['adj'], bins=bins, density=True, alpha=0.6, color=COLORS[0], label='相邻交互对')
		ax.axvline(r['adj'].mean(), color=COLORS[0], ls='--', lw=1.2)
		ax.set_title(title, fontsize=11)
		ax.set_xlabel('物品表示余弦相似度')
		ax.set_ylabel('概率密度')
		ax.legend(fontsize=8, frameon=False)
	fig.tight_layout()
	fig.savefig(os.path.join(args.out_dir, 'fig1_session_hopping_dist.png'), bbox_inches='tight')
	plt.close(fig)

	# ---------------- 图 2：单个用户的物品相似度热力图 ----------------
	def pick_user(seqs, lo=30, hi=60):
		cand = [i for i, s in enumerate(seqs) if lo <= len(s) <= hi]
		return cand[0] if cand else int(np.argmax([len(s) for s in seqs]))

	fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)
	for ax, ds in zip(axes, datasets):
		r = results[ds]
		u = pick_user(r['seqs'])
		seq = r['seqs'][u][:60]
		v = r['emb'][seq]
		sim = v @ v.T
		im = ax.imshow(sim, cmap='RdYlBu_r', vmin=-0.2, vmax=1.0, interpolation='nearest')
		ax.set_title('{} 用户 #{}（{} 次交互）'.format(
			'Amazon' if 'Grocery' in ds else 'MovieLens-1M', u, len(r['seqs'][u])), fontsize=10)
		ax.set_xlabel('交互顺序')
		ax.set_ylabel('交互顺序')
	fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, label='余弦相似度')
	fig.savefig(os.path.join(args.out_dir, 'fig2_user_similarity_heatmap.png'), bbox_inches='tight')
	plt.close(fig)

	# ---------------- 统计指标 ----------------
	out = []
	for ds in datasets:
		r = results[ds]
		hop03 = float((r['adj'] < 0.3).mean())
		hop05 = float((r['adj'] < 0.5).mean())
		out.append('{}: users={}, items={}, inter={}, avg_len={:.2f}, median_len={:.0f}, '
				   'adj_sim={:.3f}, rand_sim={:.3f}, hop_rate(sim<0.3)={:.3f}, hop_rate(sim<0.5)={:.3f}'.format(
			ds, stats[ds]['users'], stats[ds]['items'], stats[ds]['inter'], stats[ds]['avg_len'],
			stats[ds]['median_len'], r['adj'].mean(), r['rand'].mean(), hop03, hop05))
	with open(os.path.join(args.out_dir, 'session_hopping_stats.txt'), 'w', encoding='utf-8') as f:
		f.write('\n'.join(out))
	for line in out:
		print(line)


if __name__ == '__main__':
	main()
