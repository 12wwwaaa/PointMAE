"""Frozen softmax PointMAE variant; no class-conditioned registration.

Reuses the repository's grouping and patch encoder. This is not a claim of
bitwise equivalence to the official PointMAE implementation.
"""

import torch
from torch import nn

from models.backbones.pointmae.pointmae import PointTransformer


class StandardAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0, query_chunk=256):
        super().__init__()
        if dim % num_heads or query_chunk < 1:
            raise ValueError("Invalid attention dimensions or query_chunk")
        self.num_heads = num_heads
        self.scale = qk_scale if qk_scale is not None else (dim // num_heads) ** -0.5
        self.query_chunk = query_chunk
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, channels // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        kt = k.transpose(-2, -1)
        pieces = []
        # All keys remain visible to every query; chunking changes no mask.
        for start in range(0, tokens, self.query_chunk):
            logits = torch.matmul(q[:, :, start:start + self.query_chunk], kt) * self.scale
            weights = self.attn_drop(logits.softmax(dim=-1))
            pieces.append(torch.matmul(weights, v))
        result = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(result))


class StandardPointTransformer(PointTransformer):
    def __init__(self, group_size, num_group, feature_layers=(11,), query_chunk=256):
        super().__init__(group_size=group_size, num_group=num_group)
        self.feature_layers = tuple(feature_layers)
        if (not self.feature_layers or len(set(self.feature_layers)) != len(self.feature_layers)
                or tuple(sorted(self.feature_layers)) != self.feature_layers
                or self.feature_layers[0] < 0 or self.feature_layers[-1] >= self.depth):
            raise ValueError("feature_layers must be unique, increasing indices in [0, 11]")
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        for block in self.blocks.blocks:
            previous = block.attn
            block.attn = StandardAttention(
                self.trans_dim, previous.num_heads,
                qkv_bias=previous.qkv.bias is not None,
                qk_scale=previous.scale, attn_drop=previous.attn_drop.p,
                proj_drop=previous.proj_drop.p, query_chunk=query_chunk,
            )

    def forward(self, points):
        neighborhood, centers, neighbors, center_indices = self.group_divider(points)
        tokens = self.encoder(neighborhood)
        positions = self.pos_embed(centers)
        batch = points.shape[0]
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        positions = torch.cat((self.cls_pos.expand(batch, -1, -1), positions), dim=1)
        features = []
        for index, block in enumerate(self.blocks.blocks):
            tokens = block(tokens + positions)
            if index in self.feature_layers:
                features.append(self.norm(tokens)[:, 1:].transpose(1, 2).contiguous())
            if index == self.feature_layers[-1]:
                break
        return torch.cat(features, dim=1), centers, neighbors, center_indices


class FrozenStandardPointMAE(nn.Module):
    def __init__(self, checkpoint_path, group_size=128, num_group=1024,
                 feature_layers=(11,), query_chunk=256, center_input=True):
        super().__init__()
        self.group_size = group_size
        self.num_group = num_group
        self.center_input = center_input
        self.xyz_backbone = StandardPointTransformer(
            group_size, num_group, feature_layers, query_chunk
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = {}
        for key, value in checkpoint["base_model"].items():
            while key.startswith("module."):
                key = key[len("module."):]
            for prefix in ("MAE_encoder.", "base_model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            if key in state:
                raise ValueError("Duplicate checkpoint key: " + key)
            state[key] = value
        # Every tensor must match, including the pretrained classification token.
        self.xyz_backbone.load_state_dict(state, strict=True)
        self.load_report = {
            "strict": True, "matched_tensors": len(state),
            "missing_keys": [], "unexpected_keys": [],
            "feature_layers": list(feature_layers),
            "feature_channels": 384 * len(feature_layers),
            "classification_token": True, "registration": "none",
            "centering": center_input, "query_chunk": query_chunk,
        }
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, inputs):
        points = inputs["pointcloud"]
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("pointcloud must have shape [B, N, 3]")
        if points.shape[1] < max(self.num_group, self.group_size):
            raise ValueError("Too few input points for grouping")
        if not torch.isfinite(points).all():
            raise ValueError("Nonfinite point coordinates")
        device = next(self.parameters()).device
        points = points.to(device=device, dtype=torch.float32)
        if self.center_input:
            points = points - points.mean(dim=1, keepdim=True)
        features, centers, neighbors, indices = self.xyz_backbone(points.contiguous())
        return {"xyz_features": features, "center": centers,
                "ori_idx": neighbors, "center_idx": indices}
