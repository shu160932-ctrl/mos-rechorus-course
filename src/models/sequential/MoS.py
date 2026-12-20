# -*- coding: UTF-8 -*-
"""Theme-aware Mixture of Sequence for ReChorus.

Follows Lin et al. (WWW 2026): cosine routing against an EMA codebook,
global/item/window experts, and weighted multi-scale fusion. Compact GRU and
projection experts keep the course reproduction runnable on CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


class MoS(SequentialModel):
    reader = "SeqReader"
    runner = "BaseRunner"
    extra_log_args = ["emb_size", "num_experts", "window_size", "window_stride"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=64)
        parser.add_argument("--num_experts", type=int, default=5)
        parser.add_argument("--router_dim", type=int, default=32)
        parser.add_argument("--window_size", type=int, default=8)
        parser.add_argument("--window_stride", type=int, default=4)
        parser.add_argument("--ema_decay", type=float, default=0.999)
        parser.add_argument("--alpha_item", type=float, default=0.25)
        parser.add_argument("--alpha_window", type=float, default=0.25)
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.num_experts = args.num_experts
        self.router_dim = args.router_dim
        self.window_size = args.window_size
        self.window_stride = args.window_stride
        self.ema_decay = args.ema_decay
        self.alpha_item = args.alpha_item
        self.alpha_window = args.alpha_window
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.global_encoder = nn.GRU(self.emb_size, self.emb_size, batch_first=True)
        self.item_router = nn.Sequential(nn.Linear(self.emb_size, self.router_dim), nn.ReLU(), nn.Linear(self.router_dim, self.router_dim))
        self.window_router = nn.Sequential(nn.Linear(self.emb_size, self.router_dim), nn.ReLU(), nn.Linear(self.router_dim, self.router_dim))
        self.item_experts = nn.ModuleList([nn.Linear(self.emb_size, self.emb_size) for _ in range(self.num_experts)])
        self.window_experts = nn.ModuleList([nn.Linear(self.emb_size, self.emb_size) for _ in range(self.num_experts)])
        self.register_buffer("item_codebook", F.normalize(torch.randn(self.num_experts, self.router_dim), dim=-1))
        self.register_buffer("window_codebook", F.normalize(torch.randn(self.num_experts, self.router_dim), dim=-1))
        self.apply(self.init_weights)

    def _route(self, vectors, router, codebook):
        projected = F.normalize(router(vectors), dim=-1)
        scores = projected @ F.normalize(codebook, dim=-1).t()
        index = scores.argmax(dim=-1)
        return projected, scores.softmax(dim=-1), index

    @torch.no_grad()
    def _ema_update(self, projected, index, valid, codebook):
        flat_x, flat_i, flat_v = projected.reshape(-1, self.router_dim), index.reshape(-1), valid.reshape(-1).bool()
        for expert in range(self.num_experts):
            mask = flat_v & (flat_i == expert)
            if mask.any():
                centroid = F.normalize(flat_x[mask].mean(dim=0), dim=0)
                codebook[expert].mul_(self.ema_decay).add_(centroid, alpha=1 - self.ema_decay)
        codebook.copy_(F.normalize(codebook, dim=-1))

    def _expert_pool(self, vectors, index, valid, experts, query_weights):
        outputs = []
        for expert, layer in enumerate(experts):
            mask = valid & (index == expert)
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
            pooled = (vectors * mask.unsqueeze(-1)).sum(dim=1) / denom
            outputs.append(torch.tanh(layer(pooled)))
        return (torch.stack(outputs, dim=1) * query_weights.unsqueeze(-1)).sum(dim=1)

    def _windows(self, vectors, valid):
        _, length, _ = vectors.shape
        if length < self.window_size:
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1)
            pooled = (vectors * valid.unsqueeze(-1)).sum(dim=1) / denom
            return pooled.unsqueeze(1), valid.any(1, keepdim=True)
        windows, masks = [], []
        for start in range(0, length - self.window_size + 1, self.window_stride):
            chunk, mask = vectors[:, start:start + self.window_size], valid[:, start:start + self.window_size]
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
            windows.append((chunk * mask.unsqueeze(-1)).sum(dim=1) / denom)
            masks.append(mask.any(dim=1))
        return torch.stack(windows, dim=1), torch.stack(masks, dim=1)

    def forward(self, feed_dict):
        item_ids, history = feed_dict["item_id"], feed_dict["history_items"]
        lengths = feed_dict["lengths"].long()
        valid, vectors = history.gt(0), self.i_embeddings(history)
        packed = nn.utils.rnn.pack_padded_sequence(vectors, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.global_encoder(packed)
        global_user = hidden[-1]

        item_proj, _, item_index = self._route(vectors, self.item_router, self.item_codebook)
        last_pos = (lengths - 1).clamp_min(0)
        last_vec = vectors[torch.arange(vectors.size(0), device=vectors.device), last_pos]
        _, item_query, _ = self._route(last_vec, self.item_router, self.item_codebook)
        item_user = self._expert_pool(vectors, item_index, valid, self.item_experts, item_query)

        window_vec, window_valid = self._windows(vectors, valid)
        window_proj, _, window_index = self._route(window_vec, self.window_router, self.window_codebook)
        _, window_query, _ = self._route(window_vec[:, -1], self.window_router, self.window_codebook)
        window_user = self._expert_pool(window_vec, window_index, window_valid, self.window_experts, window_query)
        if self.training:
            self._ema_update(item_proj, item_index, valid, self.item_codebook)
            self._ema_update(window_proj, window_index, window_valid, self.window_codebook)

        global_weight = 1.0 - self.alpha_item - self.alpha_window
        user = global_weight * global_user + self.alpha_item * item_user + self.alpha_window * window_user
        prediction = (user.unsqueeze(1) * self.i_embeddings(item_ids)).sum(dim=-1)
        return {"prediction": prediction.view(feed_dict["batch_size"], -1)}
