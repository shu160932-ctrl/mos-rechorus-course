# -*- coding: UTF-8 -*-

import os
import logging

import numpy as np
import torch
import torch.nn.functional as F

from helpers.BaseRunner import BaseRunner


class MoSRunner(BaseRunner):
	"""为 MoS 的三阶段渐进训练切换训练阶段。

	stage 1: 骨干预热（仅全局专家 + 嵌入层）
	stage 2: 主题专家预热（冻结嵌入层与全局专家，并在此阶段开始前用 k-means 初始化码本）
	stage 3: 联合优化（全部参数可训练）
	"""

	def train(self, data_dict):
		super().train(data_dict)
		# super().train() 结束时已 load 最佳 checkpoint；用 data_dict 中的模型导出路由结果
		self.dump_routing(data_dict['train'].model)

	@torch.no_grad()
	def dump_routing(self, model):
		"""训练结束后导出每个物品被分配到的主题专家，供路由分析使用。"""
		if model is None:
			return
		emb = model.i_embeddings.weight.detach()[1:]
		assign = dict()
		for name, router in [('item', model.item_router), ('window', model.window_router)]:
			h = F.normalize(router.proj(emb), dim=-1)
			w = F.normalize(router.codebook, dim=-1)
			assign[name] = (h @ w.t()).argmax(dim=-1).cpu().numpy()
		out_dir = os.path.dirname(model.model_path)
		os.makedirs(out_dir, exist_ok=True)
		# 按数据集命名，避免不同数据集的实验结果互相覆盖
		parts = os.path.basename(model.model_path).split('.')[0].split('__')
		tag = parts[1] if len(parts) > 1 else parts[0]
		np.savez(os.path.join(out_dir, 'routing_{}.npz'.format(tag)), **assign)

	def fit(self, dataset, epoch=-1):
		model = dataset.model
		if epoch <= model.warmup_epoch:
			stage = 1
		elif epoch <= model.warmup_epoch + model.expert_warmup_epoch:
			stage = 2
		else:
			stage = 3

		if stage == 2 and model.stage == 1:
			logging.info('Stage 2 begins: initialize theme codebook with k-means.')
			model.init_theme_codebook()
		if stage != model.stage:
			logging.info('Switch training stage: {} -> {} (epoch {})'.format(model.stage, stage, epoch))
		model.set_stage(stage)
		self.current_stage = stage
		return super().fit(dataset, epoch=epoch)

	def eval_termination(self, criterion):
		# 预热阶段不做早停，避免在联合优化之前结束训练
		if getattr(self, 'current_stage', 1) < 3:
			return False
		return super().eval_termination(criterion)
