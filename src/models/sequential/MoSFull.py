# -*- coding: UTF-8 -*-

""" MoS: Theme-Aware Mixture-of-Experts for Long-Sequence Recommendation

Reference:
	"Mixture of Sequence: Theme-Aware Mixture-of-Experts for Long-Sequence Recommendation"
	Lin et al., WWW'2026.

Note:
	本文件是在 ReChorus 框架下对 MoS 的复现与迁移：
	1. 原始论文面向 CTR 预估（AUC/GAUC），这里迁移到 ReChorus 的 Top-k 序列推荐任务
	   （BPR 损失、HR/NDCG 指标），骨干网络使用 ReChorus 中的 SASRec 单层 Transformer；
	2. MoS 作为 model-agnostic MoE 插件，包含主题感知路由（码本 + EMA 更新 + k-means 初始化）
	   与多尺度融合（全局专家 / 物品专家 / 窗口专家）；
	3. 采用论文的三阶段渐进训练：骨干预热 -> 主题专家预热 -> 联合优化。

CMD example:
	python main.py --model_name MoSFull --dataset Grocery_and_Gourmet_Food --history_max 20 \
	--emb_size 64 --n_experts 3 --top_k 1 --alpha_i 0.25 --alpha_w 0.25 --epoch 25
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel
from utils import layers


class ThemeRouter(nn.Module):
	"""主题感知路由器：h(x) 投影到主题空间后与码本做余弦相似度匹配，并保留 top-k。"""

	def __init__(self, emb_size, theme_dim, n_experts, top_k, temperature):
		super().__init__()
		self.n_experts = n_experts
		self.top_k = min(top_k, n_experts)
		self.temperature = temperature
		self.proj = nn.Sequential(
			nn.Linear(emb_size, theme_dim),
			nn.GELU(),
			nn.Linear(theme_dim, theme_dim),
		)
		# 码本不可由梯度更新（论文 4.1 节），后续使用 k-means 初始化 + EMA 更新
		self.codebook = nn.Parameter(torch.randn(n_experts, theme_dim), requires_grad=False)

	def route(self, x, valid):
		"""x: [B, L, D] 物品/窗口表示; valid: [B, L] 0/1。返回 gate [B,L,K] 与主题空间表示 h [B,L,C]。"""
		h = self.proj(x)
		h_norm = F.normalize(h, dim=-1)
		w_norm = F.normalize(self.codebook, dim=-1)
		scores = (h_norm @ w_norm.t()) / self.temperature
		top_v, top_i = scores.topk(self.top_k, dim=-1)
		logits = torch.full_like(scores, -1e9)
		logits.scatter_(-1, top_i, top_v)
		soft = torch.softmax(logits, dim=-1)
		hard = torch.zeros_like(soft).scatter_(-1, top_i, 1.0)
		# straight-through：前向保持稀疏硬门控，反向借“全专家 softmax”回传梯度。
		# 注意不能对被 -1e9 掩码后的 top-k 分布求梯度：top-1 时该 softmax 恒等于 1，
		# 梯度恒为 0，路由器将完全学不到东西（退化为常数投影）。
		soft_full = torch.softmax(scores, dim=-1)
		gate = hard + soft_full - soft_full.detach()
		gate = gate * valid[..., None].float()
		assign = hard * valid[..., None].float()
		# 负载均衡项（Switch Transformer 式）：统计各专家被选中的比例与其平均软概率，
		# 抑制所有物品退到同一专家的路由坍缩
		if self.training and valid.sum() > 0:
			m = valid.float().flatten()
			f = (assign * valid[..., None].float()).sum(dim=(0, 1)) / m.sum()
			p = (soft_full * valid[..., None].float()).sum(dim=(0, 1)) / m.sum()
			self.last_balance = self.n_experts * (f * p).sum()
		return gate, assign, h

	@torch.no_grad()
	def ema_update(self, h, assign, valid, gamma):
		"""用当前 batch 内路由到各主题的物品表示均值更新码本（论文式 (4)）。"""
		mask = (assign > 0) & (valid > 0)[..., None]
		for k in range(self.n_experts):
			m = mask[..., k]
			cnt = m.sum()
			if cnt > 0:
				mean = h[m].mean(dim=0)
				self.codebook[k].mul_(gamma).add_(mean, alpha=1.0 - gamma)


class ExpertEncoder(nn.Module):
	"""以 ReChorus 的单层 Transformer 作为专家 f(·)，在子序列掩码上做因果自注意力并取末位表示。"""

	def __init__(self, dim, n_heads, dropout):
		super().__init__()
		self.block = layers.TransformerLayer(d_model=dim, d_ff=dim, n_heads=n_heads,
											 dropout=dropout, kq_same=False)

	def forward(self, seq, mask):
		B, L, _ = seq.shape
		idx = torch.arange(L, device=seq.device)
		causal = (idx[None, :, None] >= idx[None, None, :])[None]  # [1,1,L,L]：位置 i 只能看到 j<=i 的更早位置
		attn_mask = causal & mask[:, None, None, :].bool()
		# 稀疏路由后，某些查询位置之前可能没有属于该专家的物品，整行被屏蔽会导致 softmax 出现 NaN 梯度；
		# 这里为这些位置打开自注意力（其输出随后会被 mask 置零），保证数值稳定
		no_key = ~attn_mask.any(dim=-1, keepdim=True)
		self_mask = torch.eye(L, dtype=torch.bool, device=seq.device)[None, None]
		attn_mask = attn_mask | (no_key & self_mask)
		out = self.block(seq, attn_mask)
		out = out * mask[..., None]
		last = ((mask.long() * (idx + 1)).max(dim=1)[0] - 1).clamp(min=0)
		rep = out[torch.arange(B, device=seq.device), last]
		return rep


class MoSFull(SequentialModel):
	reader = 'SeqReader'
	runner = 'MoSRunner'
	extra_log_args = ['emb_size', 'n_experts', 'top_k', 'alpha_i', 'alpha_w', 'use_item', 'use_window']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of item embedding vectors.')
		parser.add_argument('--num_heads', type=int, default=2,
							help='Number of attention heads in each expert block.')
		parser.add_argument('--n_experts', type=int, default=3,
							help='Number of theme experts for item/window experts.')
		parser.add_argument('--top_k', type=int, default=1,
							help='Number of experts activated by each router.')
		parser.add_argument('--theme_dim', type=int, default=64,
							help='Dimension of the theme codebook.')
		parser.add_argument('--theme_temp', type=float, default=0.1,
							help='Temperature of the cosine routing scores.')
		parser.add_argument('--window_size', type=int, default=8,
							help='Sliding window size for window experts.')
		parser.add_argument('--stride', type=int, default=4,
							help='Sliding window stride for window experts.')
		parser.add_argument('--ema_gamma', type=float, default=0.999,
							help='EMA decay for the theme codebook.')
		parser.add_argument('--balance_beta', type=float, default=0.01,
							help='Weight of the load-balancing regularizer for routing.')
		parser.add_argument('--alpha_i', type=float, default=0.25,
							help='Fusion weight of item experts.')
		parser.add_argument('--alpha_w', type=float, default=0.25,
							help='Fusion weight of window experts.')
		parser.add_argument('--warmup_epoch', type=int, default=5,
							help='Epochs of backbone warm-up (stage 1).')
		parser.add_argument('--expert_warmup_epoch', type=int, default=3,
							help='Epochs of theme-aware expert warm-up (stage 2).')
		parser.add_argument('--use_item', type=int, default=1,
							help='Whether to use item experts (for ablation).')
		parser.add_argument('--use_window', type=int, default=1,
							help='Whether to use window experts (for ablation).')
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.num_heads = args.num_heads
		self.n_experts = args.n_experts
		self.top_k = args.top_k
		self.theme_dim = args.theme_dim
		self.theme_temp = args.theme_temp
		self.window_size = args.window_size
		self.stride = args.stride
		self.ema_gamma = args.ema_gamma
		self.balance_beta = args.balance_beta
		self.alpha_i = args.alpha_i if args.use_item else 0.0
		self.alpha_w = args.alpha_w if args.use_window else 0.0
		self.use_item = args.use_item
		self.use_window = args.use_window
		self.warmup_epoch = args.warmup_epoch
		self.expert_warmup_epoch = args.expert_warmup_epoch
		self.max_his = args.history_max
		self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
		self.stage = 1
		self._define_params()
		self.apply(self.init_weights)
		self._reset_router_init()
		self._balance_terms = list()

	@torch.no_grad()
	def _reset_router_init(self):
		"""ReChorus 默认把 Linear 权重初始化为 std=0.01，会让主题投影输出近乎常数，
		导致 k-means 码本退化、路由坍缩；这里对路由器投影改用 Xavier 初始化。"""
		for router in [self.item_router, self.window_router]:
			for m in router.proj:
				if isinstance(m, nn.Linear):
					nn.init.xavier_uniform_(m.weight)
					nn.init.zeros_(m.bias)
			nn.init.normal_(router.codebook)

	def loss(self, out_dict):
		loss = super().loss(out_dict)
		if self.training and self.balance_beta > 0 and self._balance_terms:
			loss = loss + self.balance_beta * sum(self._balance_terms) / len(self._balance_terms)
		return loss

	def _define_params(self):
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
		self.global_expert = ExpertEncoder(self.emb_size, self.num_heads, self.dropout)
		self.item_experts = nn.ModuleList([
			ExpertEncoder(self.emb_size, self.num_heads, self.dropout) for _ in range(self.n_experts)
		])
		self.window_experts = nn.ModuleList([
			ExpertEncoder(self.emb_size, self.num_heads, self.dropout) for _ in range(self.n_experts)
		])
		self.item_router = ThemeRouter(self.emb_size, self.theme_dim, self.n_experts,
									   self.top_k, self.theme_temp)
		self.window_router = ThemeRouter(self.emb_size, self.theme_dim, self.n_experts,
										 self.top_k, self.theme_temp)

	"""
	三阶段训练相关
	"""
	def set_stage(self, stage):
		if stage == self.stage:
			return
		self.stage = stage
		for name, p in self.named_parameters():
			if 'codebook' in name:
				p.requires_grad = False
			elif stage == 1:  # 仅训练骨干（全局专家、嵌入层）
				p.requires_grad = ('expert' not in name) and ('router' not in name)
			elif stage == 2:  # 冻结嵌入层与全局专家，仅训练主题专家与路由器
				p.requires_grad = ('i_embeddings' not in name) and ('p_embeddings' not in name) \
								   and ('global_expert' not in name)
			else:  # 联合优化
				p.requires_grad = True

	def customize_parameters(self):
		# 三阶段训练中参数的可训练状态会变化，因此优化器需要包含全部参数（码本除外）
		weight_p, bias_p = [], []
		for name, p in self.named_parameters():
			if 'codebook' in name:
				continue
			if 'bias' in name:
				bias_p.append(p)
			else:
				weight_p.append(p)
		return [{'params': weight_p}, {'params': bias_p, 'weight_decay': 0}]

	@torch.no_grad()
	def init_theme_codebook(self):
		"""骨干预热后，用 k-means 对投影到主题空间的物品表示聚类，初始化码本（论文 4.1 节）。"""
		from sklearn.cluster import KMeans
		emb = self.i_embeddings.weight.detach()[1:]
		for router in [self.item_router, self.window_router]:
			h = F.normalize(router.proj(emb), dim=-1).cpu().numpy()
			km = KMeans(n_clusters=self.n_experts, n_init=10, random_state=0).fit(h)
			centers = torch.from_numpy(km.cluster_centers_).float().to(self.device)
			router.codebook.copy_(centers)

	"""
	前向过程
	"""
	@staticmethod
	def _safe_mask(mask, valid, last_idx):
		# 某些样本可能没有物品被路由到某个专家，这里回退到其最后一个有效物品，避免注意力全为 -inf
		empty = mask.sum(dim=1) == 0
		if empty.any():
			mask = mask.clone()
			mask[empty, last_idx[empty]] = 1.0
		return mask * valid

	def _build_windows(self, his, valid):
		B, L, D = his.shape
		starts = list(range(0, L, self.stride))
		w_emb = his.new_zeros(B, len(starts), D)
		w_valid = his.new_zeros(B, len(starts))
		for m, st in enumerate(starts):
			end = min(st + self.window_size, L)
			seg, seg_mask = his[:, st:end], valid[:, st:end]
			cnt = seg_mask.sum(dim=1).clamp(min=1)
			w_emb[:, m] = (seg * seg_mask[..., None]).sum(dim=1) / cnt[:, None]
			w_valid[:, m] = (seg_mask.sum(dim=1) > 0).float()
		return w_emb, w_valid

	def forward(self, feed_dict):
		self.check_list = []
		self._balance_terms = list()
		i_ids = feed_dict['item_id']  # [B, n_candidates]
		history = feed_dict['history_items']  # [B, history_max]
		lengths = feed_dict['lengths']  # [B]
		B, L = history.shape
		valid = (history > 0).long()
		last_idx = (lengths - 1).clamp(min=0)

		his = self.i_embeddings(history)  # [B, L, D]
		position = (lengths[:, None] - self.len_range[None, :L]) * valid
		his_pos = his + self.p_embeddings(position)

		# 全局专家：完整历史序列（退化为 SASRec 骨干）
		y_g = self.global_expert(his_pos, valid.float())

		# 训练时按阶段选择融合方式；评估时始终使用完整 MoS，保证模型选择口径一致
		stage = self.stage if self.training else 3
		if stage == 1:
			y = y_g
		elif stage == 2:  # 主题专家预热：忽略全局专家
			if self.use_item and self.use_window:
				y = 0.5 * self._item_expert_branch(his, his_pos, valid, last_idx) \
					+ 0.5 * self._window_expert_branch(his, valid)
			elif self.use_item:
				y = self._item_expert_branch(his, his_pos, valid, last_idx)
			else:
				y = self._window_expert_branch(his, valid)
		else:
			a_i, a_w = self.alpha_i, self.alpha_w
			total = a_i + a_w
			if total > 1.0:
				a_i, a_w = a_i / total, a_w / total
			y = (1.0 - a_i - a_w) * y_g
			if a_i > 0:
				y = y + a_i * self._item_expert_branch(his, his_pos, valid, last_idx)
			if a_w > 0:
				y = y + a_w * self._window_expert_branch(his, valid)

		i_vectors = self.i_embeddings(i_ids)
		prediction = (y[:, None, :] * i_vectors).sum(-1)
		return {'prediction': prediction.view(B, -1)}

	def _item_expert_branch(self, his, his_pos, valid, last_idx):
		gate, assign, h = self.item_router.route(his, valid.float())  # [B,L,K]
		if self.training:
			self.item_router.ema_update(h.detach(), assign, valid.float(), self.ema_gamma)
			self._balance_terms.append(self.item_router.last_balance)
		reps = []
		for k in range(self.n_experts):
			m = self._safe_mask(assign[..., k], valid.float(), last_idx)
			reps.append(self.item_experts[k](his_pos, m))
		reps = torch.stack(reps, dim=1)  # [B, K, D]
		gate_last = gate[torch.arange(his.size(0), device=his.device), last_idx]  # [B, K]
		return (gate_last[..., None] * reps).sum(dim=1)

	def _window_expert_branch(self, his, valid):
		w_emb, w_valid = self._build_windows(his, valid)  # [B, M, D]
		B, M, _ = w_emb.shape
		w_last = (w_valid.sum(dim=1).long() - 1).clamp(min=0)
		w_pos = (w_valid.sum(dim=1).long()[:, None] - 1 - torch.arange(M, device=his.device)[None, :]).clamp(min=0)
		w_input = w_emb + self.p_embeddings(w_pos) * w_valid[..., None]

		gate, assign, h = self.window_router.route(w_emb, w_valid)
		if self.training:
			self.window_router.ema_update(h.detach(), assign, w_valid, self.ema_gamma)
			self._balance_terms.append(self.window_router.last_balance)
		reps = []
		for k in range(self.n_experts):
			m = self._safe_mask(assign[..., k], w_valid, w_last)
			reps.append(self.window_experts[k](w_input, m))
		reps = torch.stack(reps, dim=1)
		gate_last = gate[torch.arange(B, device=his.device), w_last]
		return (gate_last[..., None] * reps).sum(dim=1)
