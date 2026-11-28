"""
ViT-S/16 encoder shared by both SSL branches (weights are NOT shared).

* Input: (B, C, 128, 256) -> 8 x 16 = 128 patch tokens (rows = depth z,
  columns = lateral x) + a learnable [class] token.
* Fixed 2-D sin-cos positional embeddings.
* Per-channel patch embedding:  token = sum_c E_c(x_c) + b.  For an unmasked
  input this is exactly a standard Conv2d(C, d, 16, 16) patch embedding, but it
  lets us mask a patch *in one channel only* by swapping E_c(x_c) for a learned
  per-channel mask embedding.  That gives:
      - grayscale branch (C=1): SimMIM-style masked modelling with any mask
        geometry (random / depth stripe / A-line dropout) in the same batch;
      - pseudo-RGB branch (C=3): channel-decoupled masking and full-channel
        masking for cross-channel prediction.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def sincos_pos_embed_2d(dim: int, gh: int, gw: int) -> torch.Tensor:
    assert dim % 4 == 0
    def _1d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gy, gx = np.meshgrid(np.arange(gh, dtype=np.float64), np.arange(gw, dtype=np.float64), indexing="ij")
    emb = np.concatenate([_1d(dim // 2, gy), _1d(dim // 2, gx)], axis=1)  # (gh*gw, dim)
    return torch.from_numpy(emb).float()


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.n1(x)))
        return x + self.dp(self.mlp(self.n2(x)))


class PerChannelPatchEmbed(nn.Module):
    def __init__(self, in_ch: int, dim: int, patch: int):
        super().__init__()
        self.C, self.dim, self.p = in_ch, dim, patch
        self.proj = nn.Conv2d(in_ch, in_ch * dim, kernel_size=patch, stride=patch, groups=in_ch, bias=False)
        self.bias = nn.Parameter(torch.zeros(dim))
        self.mask_token = nn.Parameter(torch.zeros(in_ch, dim))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, x: torch.Tensor, chan_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x (B,C,H,W); chan_mask (B,C,N) bool, True = masked. Returns (B,N,dim)."""
        B, C, H, W = x.shape
        e = self.proj(x)                                   # (B, C*dim, gh, gw)
        e = e.view(B, C, self.dim, -1).transpose(2, 3)     # (B, C, N, dim)
        if chan_mask is not None:
            m = chan_mask.unsqueeze(-1).to(e.dtype)        # (B,C,N,1)
            e = e * (1 - m) + self.mask_token.view(1, C, 1, -1).to(e.dtype) * m
        return e.sum(1) + self.bias


class ViTEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, img_size: Tuple[int, int] = (128, 256), patch: int = 16,
                 dim: int = 384, depth: int = 12, heads: int = 6, mlp_ratio: float = 4.0,
                 drop_path: float = 0.1, grad_checkpointing: bool = False):
        super().__init__()
        self.in_ch, self.dim, self.patch = in_ch, dim, patch
        self.grad_checkpointing = grad_checkpointing
        self.gh, self.gw = img_size[0] // patch, img_size[1] // patch
        self.num_patches = self.gh * self.gw
        self.patch_embed = PerChannelPatchEmbed(in_ch, dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", sincos_pos_embed_2d(dim, self.gh, self.gw).unsqueeze(0), persistent=False)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init)
        w = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, chan_mask: Optional[torch.Tensor] = None):
        """Returns (cls (B,dim), patch_tokens (B,N,dim)) after the final LayerNorm."""
        t = self.patch_embed(x, chan_mask) + self.pos_embed
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], dim=1)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False)
            else:
                t = blk(t)
        t = self.norm(t)
        return t[:, 0], t[:, 1:]

    @torch.no_grad()
    def embed(self, x: torch.Tensor, pool: str = "cls") -> torch.Tensor:
        cls, tok = self.forward(x)
        if pool == "cls":
            return cls
        if pool == "mean":
            return tok.mean(1)
        if pool == "cls_mean":
            return torch.cat([cls, tok.mean(1)], dim=1)
        raise ValueError(pool)

    def tokens_to_grid(self, tok: torch.Tensor) -> torch.Tensor:
        """(B,N,d) -> (B,d,gh,gw)"""
        B, N, d = tok.shape
        return tok.transpose(1, 2).reshape(B, d, self.gh, self.gw)


def build_encoder(cfg_model: dict, in_ch: int) -> ViTEncoder:
    return ViTEncoder(in_ch=in_ch,
                      img_size=tuple(cfg_model.get("img_size", (128, 256))),
                      patch=cfg_model.get("patch", 16),
                      dim=cfg_model.get("dim", 384),
                      depth=cfg_model.get("depth", 12),
                      heads=cfg_model.get("heads", 6),
                      mlp_ratio=cfg_model.get("mlp_ratio", 4.0),
                      drop_path=cfg_model.get("drop_path", 0.1),
                      grad_checkpointing=cfg_model.get("grad_checkpointing", False))
