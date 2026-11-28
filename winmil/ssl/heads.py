"""Prediction heads, MAE decoder and DINO components."""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit import Block, sincos_pos_embed_2d


# ----------------------------------------------------------------------------- utilities
def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B,C,H,W) -> (B,N,C,p*p), N row-major over the (H/p, W/p) grid."""
    B, C, H, W = x.shape
    gh, gw = H // p, W // p
    x = x.view(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, gh * gw, C, p * p)


def tokens_to_map(pred: torch.Tensor, gh: int, gw: int, cout: int, q: int) -> torch.Tensor:
    """(B,N,cout*q*q) -> (B,cout,gh*q,gw*q)."""
    B = pred.shape[0]
    x = pred.view(B, gh, gw, cout, q, q).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, cout, gh * q, gw * q)


def mlp(in_dim, hidden, out_dim, n_layers=2):
    layers, d = [], in_dim
    for _ in range(n_layers - 1):
        layers += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- heads
class PixelHead(nn.Module):
    """Token-wise linear map to a (cout, q, q) pixel block -> dense map at (H/down, W/down)."""
    def __init__(self, dim, cout, patch, down, gh, gw, hidden=None):
        super().__init__()
        self.q = patch // down
        self.cout, self.gh, self.gw = cout, gh, gw
        out = cout * self.q * self.q
        self.net = mlp(dim, hidden or dim, out, 2)

    def forward(self, tok):                                   # tok (B,N,d)
        return tokens_to_map(self.net(tok), self.gh, self.gw, self.cout, self.q)


class ConvHead(nn.Module):
    """3x3 conv head on the token grid -> (B,cout,gh,gw)."""
    def __init__(self, dim, cout, k=3, hidden=192):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, hidden, k, padding=k // 2), nn.GELU(), nn.Conv2d(hidden, cout, 1))

    def forward(self, grid):
        return self.net(grid)


class ColumnHead(nn.Module):
    """Pools tokens over depth for each lateral column -> per-A-line-group outputs (B, n_out, n_alines)."""
    def __init__(self, dim, n_out, n_alines, gw, hidden=256):
        super().__init__()
        assert n_alines % gw == 0, "n_alines must be a multiple of the token grid width"
        self.per = n_alines // gw
        self.n_out = n_out
        self.net = mlp(dim, hidden, n_out * self.per, 2)

    def forward(self, grid):                                  # (B,d,gh,gw)
        col = grid.mean(2).transpose(1, 2)                    # (B,gw,d)
        o = self.net(col).view(col.shape[0], col.shape[1], self.n_out, self.per)
        return o.permute(0, 2, 1, 3).flatten(2)               # (B,n_out,gw*per)


class RowHead(nn.Module):
    """Pools tokens over lateral for each depth row -> per-depth-bin outputs (B, n_out, n_depth)."""
    def __init__(self, dim, n_out, n_depth, gh, hidden=256):
        super().__init__()
        assert n_depth % gh == 0, "n_depth must be a multiple of the token grid height"
        self.per = n_depth // gh
        self.n_out = n_out
        self.net = mlp(dim, hidden, n_out * self.per, 2)

    def forward(self, grid):
        row = grid.mean(3).transpose(1, 2)                    # (B,gh,d)
        o = self.net(row).view(row.shape[0], row.shape[1], self.n_out, self.per)
        return o.permute(0, 2, 1, 3).flatten(2)


# ----------------------------------------------------------------------------- MAE decoder
class MAEDecoder(nn.Module):
    """Asymmetric light decoder over ALL tokens (SimMIM-style encoder input). Discarded after pre-training."""
    def __init__(self, enc_dim, out_ch, patch, gh, gw, dim=256, depth=4, heads=8):
        super().__init__()
        self.embed = nn.Linear(enc_dim, dim)
        self.register_buffer("pos", sincos_pos_embed_2d(dim, gh, gw).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pred = nn.Linear(dim, out_ch * patch * patch)
        self.out_ch, self.p = out_ch, patch

    def forward(self, tok):                                   # (B,N,enc_dim) -> (B,N,C,p*p)
        x = self.embed(tok) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.pred(self.norm(x))
        return x.view(x.shape[0], x.shape[1], self.out_ch, self.p * self.p)


# ----------------------------------------------------------------------------- DINO
class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=4096, hidden=1024, bottleneck=256, n_layers=3):
        super().__init__()
        self.mlp = mlp(in_dim, hidden, bottleneck, n_layers)
        self.last_v = nn.Parameter(torch.empty(out_dim, bottleneck))
        nn.init.trunc_normal_(self.last_v, std=0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)
        return F.linear(x, F.normalize(self.last_v, dim=-1))  # weight-normalised prototypes (g = 1)


class DINOLoss(nn.Module):
    def __init__(self, out_dim, student_temp=0.1, center_momentum=0.9, entropy_weight=0.0):
        super().__init__()
        self.st = student_temp
        self.cm = center_momentum
        self.ent_w = entropy_weight
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, s_out: List[torch.Tensor], t_out: List[torch.Tensor], teacher_temp: float):
        t_probs = [F.softmax((t.float() - self.center) / teacher_temp, dim=-1).detach() for t in t_out]
        s_logp = [F.log_softmax(s.float() / self.st, dim=-1) for s in s_out]
        loss, n = 0.0, 0
        for i, tp in enumerate(t_probs):
            for j, sl in enumerate(s_logp):
                if i == j:
                    continue
                loss = loss + (-(tp * sl).sum(-1)).mean()
                n += 1
        loss = loss / max(n, 1)
        if self.ent_w > 0:   # mean-entropy regulariser against collapse on a small cohort
            p_mean = torch.cat([sl.exp() for sl in s_logp]).mean(0)
            ent = -(p_mean * torch.log(p_mean + 1e-8)).sum()
            loss = loss - self.ent_w * ent / math.log(p_mean.numel())
        self._update_center(torch.cat(t_out).float())
        return loss

    @torch.no_grad()
    def _update_center(self, t):
        c = t.mean(0, keepdim=True)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(c); c /= torch.distributed.get_world_size()
        self.center.mul_(self.cm).add_(c, alpha=1 - self.cm)


def info_nce(q: torch.Tensor, k: torch.Tensor, tau: float, group: Optional[torch.Tensor] = None) -> torch.Tensor:
    """q,k (B,D) normalised; positives on the diagonal. Off-diagonal pairs from the same group
    (same aspect / volume) are removed from the negatives."""
    logits = q.float() @ k.float().t() / tau
    if group is not None:
        same = group.view(-1, 1) == group.view(1, -1)
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(q.shape[0], device=q.device))


class PatchDistillLoss(nn.Module):
    """iBOT masked-patch self-distillation: CE(teacher softmax((t - c)/T_t), student softmax(s/T_s))."""

    def __init__(self, out_dim, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.st, self.cm = student_temp, center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, s: torch.Tensor, t: torch.Tensor, teacher_temp: float) -> torch.Tensor:
        tp = F.softmax((t.float() - self.center) / teacher_temp, dim=-1).detach()
        loss = -(tp * F.log_softmax(s.float() / self.st, dim=-1)).sum(-1).mean()
        with torch.no_grad():
            self.center.mul_(self.cm).add_(t.float().mean(0, keepdim=True), alpha=1 - self.cm)
        return loss


def koleo_loss(x: torch.Tensor) -> torch.Tensor:
    """Kozachenko-Leonenko entropy estimator regulariser (DINOv2): pushes each embedding away
    from its nearest neighbour in the batch -> uniform spread, higher effective rank."""
    x = F.normalize(x.float(), dim=-1)
    with torch.no_grad():
        sim = x @ x.t()
        sim.fill_diagonal_(-2.0)
        nn_idx = sim.argmax(1)
    d = (x - x[nn_idx]).norm(dim=-1)
    return -torch.log(d + 1e-8).mean()
