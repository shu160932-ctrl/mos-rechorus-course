# -*- coding: UTF-8 -*-
"""绘制 MoS 在 ReChorus 中的模型结构示意图（论文 Figure 3 的复现版）。"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

C_EMB = '#DCE9F7'
C_GLB = '#E8E3F3'
C_ITEM = '#FBE3D0'
C_WIN = '#DDEEDD'
C_FUSE = '#F6E2E2'
C_TRAIN = '#F7F7F7'
EDGE = '#5A5A5A'


def box(ax, x, y, w, h, text, color, fs=9, bold=False, ls='-'):
	p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.0',
					   linewidth=0.9, edgecolor=EDGE, facecolor=color, linestyle=ls)
	ax.add_patch(p)
	ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
			fontweight='bold' if bold else 'normal', linespacing=1.45)
	return (x, y, w, h)


def arrow(ax, p1, p2, color=EDGE, ls='-', lw=1.0, rad=0.0):
	a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=9, color=color,
						linewidth=lw, linestyle=ls,
						connectionstyle='arc3,rad={}'.format(rad), shrinkA=1, shrinkB=1)
	ax.add_patch(a)


def main():
	fig, ax = plt.subplots(figsize=(13.2, 7.2), dpi=200)
	ax.set_xlim(0, 100)
	ax.set_ylim(0, 100)
	ax.axis('off')

	# ---------------- 顶部：三阶段训练 ----------------
	ax.text(2, 96, '训练策略（三阶段渐进）', fontsize=10.5, fontweight='bold', color='#333333')
	stages = [('Stage 1  骨干预热', '仅训练全局专家 $f_G$ 与嵌入层'),
			  ('Stage 2  专家预热', 'k-means 初始化码本；冻结骨干，\n训练物品/窗口专家与路由'),
			  ('Stage 3  联合优化', '解冻全部参数，端到端微调')]
	for i, (title, desc) in enumerate(stages):
		x = 2 + i * 33.2
		p = FancyBboxPatch((x, 79.5), 30.5, 14.0, boxstyle='round,pad=0.3,rounding_size=1.0',
						   linewidth=0.8, edgecolor='#999999', facecolor=C_TRAIN, linestyle='--')
		ax.add_patch(p)
		ax.text(x + 15.25, 89.5, title, ha='center', va='center', fontsize=9, fontweight='bold')
		ax.text(x + 15.25, 84.0, desc, ha='center', va='center', fontsize=7.4,
				color='#444444', linespacing=1.35)
		if i < 2:
			arrow(ax, (x + 30.8, 86.5), (x + 33.2, 86.5), ls='--', lw=0.9)

	# ---------------- 输入 ----------------
	box(ax, 2, 60, 15, 10, '用户历史序列\n$x_1,x_2,\\ldots,x_T$', C_EMB, 9)
	box(ax, 2, 42, 15, 10, '共享物品嵌入\n$\\mathbf{E}\\in\\mathbb{R}^{|V|\\times d}$', C_EMB, 9)
	arrow(ax, (9.5, 60), (9.5, 52))

	# ---------------- 全局专家 ----------------
	box(ax, 27, 65, 24, 10, '全局专家 $f_G$\n单层因果 Transformer', C_GLB, 8.8)
	arrow(ax, (17, 65.5), (27, 70.5), rad=-0.12)

	# ---------------- 物品级分支 ----------------
	box(ax, 22, 47.5, 29, 11,
		'物品级主题路由\n$h(\\cdot)$ 投影 + 码本 $\\mathbf{W}$ 余弦相似度 top-$k$', C_ITEM, 8.2)
	arrow(ax, (17, 47), (22, 51.5), rad=0.08)

	box(ax, 22, 36, 29, 7.0, '按主题拆分的子序列 $\\mathcal{S}^{(i)}$（保留时序）', '#FFF6EC', 8.2)
	arrow(ax, (36.5, 47.5), (36.5, 43.0))

	item_ys = [51.0, 42.5, 34.0]
	for i, y in enumerate(item_ys):
		box(ax, 58, y, 17, 6.5, '物品专家 $f_I^{{(%d)}}$' % (i + 1), C_ITEM, 8.6)
	arrow(ax, (51, 41), (58, 54.2), rad=0.03)
	arrow(ax, (51, 40), (58, 45.7), rad=0.0)
	arrow(ax, (51, 39), (58, 37.2), rad=-0.03)
	ax.text(66.5, 31.5, '$\\cdots$（共 $K$ 个）', fontsize=8.2, ha='center', color='#555555')

	# ---------------- 窗口级分支 ----------------
	box(ax, 2, 15, 18, 10, '滑动窗口\n$w=8,\\ s=4$', C_WIN, 9)
	arrow(ax, (9.5, 42), (9.5, 25))
	box(ax, 26, 15, 23, 10, '窗口表示 + 窗口级路由\n（与物品路由共享码本）', C_WIN, 8.2)
	arrow(ax, (20, 20), (26, 20))
	for i, y in enumerate([16.5, 8.2]):
		box(ax, 58, y, 17, 6.5, '窗口专家 $f_W^{{(%d)}}$' % (i + 1), C_WIN, 8.6)
	arrow(ax, (49, 21), (58, 19.8), rad=0.0)
	arrow(ax, (49, 19), (58, 11.5), rad=-0.03)
	ax.text(66.5, 4.6, '$\\cdots$（共 $K$ 个）', fontsize=8.2, ha='center', color='#555555')

	# ---------------- 融合与打分 ----------------
	box(ax, 78.5, 30, 16, 43,
		'加权融合\n\n$\\mathbf{y}=(1-\\alpha_I-\\alpha_W)\\mathbf{y}_G$\n$+\\alpha_I\\mathbf{y}_I+\\alpha_W\\mathbf{y}_W$',
		C_FUSE, 7.9)
	arrow(ax, (51, 69), (78.5, 64.5), rad=-0.04)
	arrow(ax, (75, 52), (78.5, 53), rad=0.0)
	arrow(ax, (75, 18), (78.5, 39), rad=0.12)

	box(ax, 78.5, 17, 16, 9, '与候选物品点积\n$\\hat{y}_{u,v}=\\mathbf{y}^\\top\\mathbf{e}_v$', 'white', 8.3)
	arrow(ax, (86.5, 30), (86.5, 26))
	box(ax, 78.5, 4, 16, 9, 'BPR 损失\n（Top-k 推荐）', 'white', 8.3)
	arrow(ax, (86.5, 17), (86.5, 13))

	ax.text(50, 1.0, '橙色：物品级多尺度专家；绿色：窗口级专家；紫色：全局骨干专家',
			fontsize=7.4, color='#666666', ha='center')

	out = os.path.join(os.path.dirname(__file__), '..', 'report', 'figures',
					   'fig3_mos_architecture.png')
	fig.savefig(out, bbox_inches='tight', facecolor='white')
	plt.close(fig)
	print('saved', out)


if __name__ == '__main__':
	main()
