# -*- coding: UTF-8 -*-
"""路由行为分析：统计不同流行度物品被分配给各主题专家的比例。

描述不同流行度分组的物品路由比例及总体专家负载。
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, 'report', 'figures')


def load_routing(path):
	"""只读取已导出的物品分派数组。"""
	with np.load(path, allow_pickle=False) as arrays:
		routing = arrays['item']
	if routing.ndim != 1 or not routing.size or routing.dtype.kind not in 'iu' or routing.min() < 0:
		raise ValueError(f'无效的物品路由数组 {path}')
	return routing


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--dataset', type=str, default='Grocery_and_Gourmet_Food')
	parser.add_argument('--assignments', help='路由分派 NPZ 文件。默认使用组员的全量实验导出。')
	args = parser.parse_args()

	path = args.assignments or os.path.join(ROOT, 'evidence', 'full', 'routing', f'routing_{args.dataset}.npz')
	routing = load_routing(path)
	n_items = len(routing)
	train = pd.read_csv(os.path.join(ROOT, 'data', args.dataset, 'train.csv'), sep='\t')
	freq = np.bincount(train.item_id.values, minlength=n_items + 2)[1:n_items + 1]

	order = np.argsort(-freq)
	groups = {'Top-100': order[:100], '101-500': order[100:500],
			  '501-2000': order[500:2000], '其余（长尾）': order[2000:]}
	k = int(max(int(routing.max()) + 1, 1))
	proportions = np.zeros((len(groups), k))
	for i, (_, idx) in enumerate(groups.items()):
		cnt = np.bincount(routing[idx], minlength=k)
		total = cnt.sum()
		proportions[i] = cnt / total if total > 0 else 0.0
	total_cnt = np.bincount(routing, minlength=k)  # 每个专家分到的物品总数

	fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=200,
							 gridspec_kw={'width_ratios': [1.35, 1]})
	ax = axes[0]
	bottom = np.zeros(len(groups))
	colors = ['#4F81BD', '#9BBB59', '#F79646', '#8064A2']
	names = list(groups.keys())
	for e in range(k):
		ax.bar(names, proportions[:, e], bottom=bottom, color=colors[e % len(colors)],
			   width=0.62, label='专家 {}'.format(e + 1), edgecolor='white', linewidth=0.6)
		bottom += proportions[:, e]
	ax.axhline(1.0 / max(k, 1), color='#333333', ls='--', lw=1.0, label='均匀分配基线')
	ax.set_ylabel('物品占比')
	ax.set_ylim(0, 1.05)
	ax.set_title('不同流行度物品的主题专家分配', fontsize=10)
	ax.tick_params(axis='x', labelsize=8.5)
	ax.legend(frameon=False, fontsize=7.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.16))
	for s in ['top', 'right']:
		ax.spines[s].set_visible(False)

	ax = axes[1]
	experts = ['专家 {}'.format(e + 1) for e in range(k)]
	ax.bar(experts, total_cnt, color=[colors[e % len(colors)] for e in range(k)],
		   width=0.55, edgecolor='white', linewidth=0.6)
	# 若发生路由坍缩（某一专家占比 > 90%），给出标注
	dominant_share = total_cnt.max() / max(total_cnt.sum(), 1)
	if dominant_share > 0.9:
		ax.text(0.5, 0.92, '路由坍缩：最大专家占 {:.0f}%'.format(dominant_share * 100),
				transform=ax.transAxes, ha='center', fontsize=8.5,
				bbox=dict(boxstyle='round,pad=0.3', fc='#FFF2CC', ec='#BF9000', lw=0.8))
	ax.set_ylabel('分配到该专家的物品数')
	ax.set_title('物品在主题专家间的整体分布', fontsize=10)
	ax.grid(axis='y', ls=':', alpha=0.45)
	for s in ['top', 'right']:
		ax.spines[s].set_visible(False)

	fig.tight_layout()
	os.makedirs(FIG_DIR, exist_ok=True)
	out = os.path.join(FIG_DIR, 'fig9_routing_{}.png'.format(args.dataset.split('_')[0]))
	fig.savefig(out, bbox_inches='tight')
	plt.close(fig)
	print('saved', out)
	print('expert counts:', total_cnt.tolist())
	print('dominant share: {:.3f}'.format(dominant_share))


if __name__ == '__main__':
	main()
