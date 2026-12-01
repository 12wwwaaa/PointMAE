"""Stateless masked feature reconstruction baseline with a latent bottleneck.

Masked targets are excluded from the reconstructor's context. Frozen backbone
features themselves can still share information through overlapping patches
and global attention; this is not raw-input blind-spot reconstruction.
"""

import hashlib

import numpy as np
import torch
from torch import nn


class CrossBlock(nn.Module):
    def __init__(self, hidden_dim, nhead, feedforward_dim):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, nhead, dropout=0.0, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, feedforward_dim), nn.GELU(),
                                 nn.Linear(feedforward_dim, hidden_dim))

    def forward(self, query, context):
        normalized_context = self.context_norm(context)
        update = self.attention(self.query_norm(query), normalized_context,
                                normalized_context, need_weights=False)[0]
        query = query + update
        return query + self.ffn(self.ffn_norm(query))


class LatentBlock(nn.Module):
    def __init__(self, hidden_dim, nhead, feedforward_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, nhead, dropout=0.0, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, feedforward_dim), nn.GELU(),
                                 nn.Linear(feedforward_dim, hidden_dim))

    def forward(self, tokens):
        normalized = self.norm(tokens)
        tokens = tokens + self.attention(normalized, normalized, normalized, need_weights=False)[0]
        return tokens + self.ffn(self.ffn_norm(tokens))


def masked_reconstruction_loss(output):
    error = (output["feature_rec"] - output["feature_align"]).square().mean(dim=1)
    mask = output["loss_mask"]
    if mask.shape != error.shape or not mask.any():
        raise ValueError("loss_mask must select reconstruction targets")
    return error.masked_select(mask).mean()


class MaskedLatentReconstructor(nn.Module):
    def __init__(self, inplanes=384, hidden_dim=256, nhead=8, num_latents=128,
                 latent_depth=2, decoder_depth=2, feedforward_dim=1024, folds=4,
                 eval_mask_mode="geometry_hash"):
        super().__init__()
        if (inplanes < 1 or hidden_dim < 1 or nhead < 1 or hidden_dim % nhead
                or num_latents < 1 or latent_depth < 0 or decoder_depth < 1 or folds < 2):
            raise ValueError("Invalid masked reconstruction architecture")
        self.inplanes = inplanes
        self.folds = folds
        if eval_mask_mode not in ("geometry_hash", "index"):
            raise ValueError("eval_mask_mode must be geometry_hash or index")
        self.eval_mask_mode = eval_mask_mode
        self.input_proj = nn.Linear(inplanes, hidden_dim)
        self.pos_embed = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(),
                                       nn.Linear(hidden_dim, hidden_dim))
        self.latent_queries = nn.Parameter(torch.empty(1, num_latents, hidden_dim))
        self.mask_query = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.normal_(self.latent_queries, std=0.02)
        nn.init.normal_(self.mask_query, std=0.02)
        self.context_encoder = CrossBlock(hidden_dim, nhead, feedforward_dim)
        self.latent_blocks = nn.ModuleList([
            LatentBlock(hidden_dim, nhead, feedforward_dim) for _ in range(latent_depth)
        ])
        self.decoder_blocks = nn.ModuleList([
            CrossBlock(hidden_dim, nhead, feedforward_dim) for _ in range(decoder_depth)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, inplanes)

    @staticmethod
    def _gather(tokens, indices):
        return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))

    def _predict_split(self, features, centers, targets, context):
        # The reconstruction path never reads features at target indices.
        visible_features = self._gather(features.transpose(1, 2), context)
        visible_centers = self._gather(centers, context)
        visible = self.input_proj(visible_features) + self.pos_embed(visible_centers)
        latent = self.context_encoder(self.latent_queries.expand(features.shape[0], -1, -1), visible)
        for block in self.latent_blocks:
            latent = block(latent)
        query = self.mask_query + self.pos_embed(self._gather(centers, targets))
        for block in self.decoder_blocks:
            query = block(query, latent)
        return self.output_proj(self.output_norm(query)).transpose(1, 2)

    def forward(self, inputs, target_indices=None):
        features = inputs["xyz_features"].detach()
        centers = inputs["center"].detach()
        if features.ndim != 3 or features.shape[1] != self.inplanes:
            raise ValueError("xyz_features must have shape [B, inplanes, N]")
        batch, channels, count = features.shape
        if centers.shape != (batch, count, 3) or count < self.folds:
            raise ValueError("Invalid centers or insufficient tokens for masking")
        all_indices = torch.arange(count, device=features.device).expand(batch, -1)
        reconstruction = torch.zeros_like(features)
        loss_mask = torch.zeros((batch, count), dtype=torch.bool, device=features.device)
        if target_indices is not None or self.training:
            if target_indices is None:
                target_count = max(1, count // self.folds)
                target_indices = torch.rand(batch, count, device=features.device).argsort(dim=1)[:, :target_count]
            if (target_indices.ndim != 2 or target_indices.shape[0] != batch
                    or target_indices.shape[1] < 1 or target_indices.shape[1] >= count
                    or target_indices.dtype != torch.long or target_indices.device != features.device
                    or target_indices.min() < 0 or target_indices.max() >= count):
                raise ValueError("target_indices must be valid nonempty [B, T] long indices")
            loss_mask.scatter_(1, target_indices, True)
            if not torch.all(loss_mask.sum(dim=1) == target_indices.shape[1]):
                raise ValueError("Duplicate target indices")
            context = all_indices.masked_select(~loss_mask).reshape(batch, -1)
            predicted = self._predict_split(features, centers, target_indices, context)
            reconstruction = reconstruction.scatter(
                2, target_indices.unsqueeze(1).expand(-1, channels, -1), predicted
            )
        else:
            # Use per-cloud shuffled folds to match random training masks.
            # The seed comes from cloud geometry, so evaluation is repeatable
            # and independent of dataset order and global RNG state.
            for fold in range(self.folds):
                per_cloud = []
                for batch_index in range(batch):
                    if self.eval_mask_mode == "index":
                        targets = np.arange(count)[np.arange(count) % self.folds == fold]
                    else:
                        geometry = centers[batch_index].detach().contiguous().cpu().numpy()
                        canonical_order = np.lexsort(
                            (geometry[:, 2], geometry[:, 1], geometry[:, 0])
                        )
                        canonical_geometry = geometry[canonical_order]
                        seed = int.from_bytes(
                            hashlib.blake2b(canonical_geometry.tobytes(), digest_size=8).digest(),
                            byteorder="little",
                        ) % (2 ** 32)
                        permutation = np.random.RandomState(seed).permutation(count)
                        canonical_targets = np.array_split(permutation, self.folds)[fold]
                        targets = canonical_order[canonical_targets]
                    per_cloud.append(targets)
                targets = torch.as_tensor(
                    np.stack(per_cloud), dtype=torch.long, device=features.device
                )
                visible = torch.ones((batch, count), dtype=torch.bool, device=features.device)
                visible.scatter_(1, targets, False)
                context = all_indices.masked_select(visible).reshape(batch, -1)
                predicted = self._predict_split(features, centers, targets, context)
                reconstruction = reconstruction.scatter(
                    2, targets.unsqueeze(1).expand(-1, channels, -1), predicted
                )
            loss_mask.fill_(True)
        score = torch.linalg.vector_norm(reconstruction - features, dim=1, keepdim=True)
        score = score * loss_mask.unsqueeze(1)
        return {"feature_rec": reconstruction, "feature_align": features,
                "loss_mask": loss_mask, "pred": score}
