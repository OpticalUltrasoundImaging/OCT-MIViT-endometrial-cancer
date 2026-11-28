"""
Mask generators.  Masks are boolean (B, C, N) with True = masked, where N = gh*gw
patch tokens laid out row-major (row = depth band, column = lateral band).
"""
from __future__ import annotations

import torch


def random_patch_mask(B: int, gh: int, gw: int, ratio: float, device) -> torch.Tensor:
    N = gh * gw
    n = max(1, int(round(ratio * N)))
    noise = torch.rand(B, N, device=device)
    idx = noise.argsort(1)[:, :n]
    m = torch.zeros(B, N, dtype=torch.bool, device=device)
    m.scatter_(1, idx, True)
    return m


def depth_stripe_mask(B: int, gh: int, gw: int, ratio: float, device) -> torch.Tensor:
    """Contiguous band of depth rows (simulated shadowing / low-SNR window)."""
    n_rows = max(1, min(gh - 1, int(round(ratio * gh))))
    start = torch.randint(0, gh - n_rows + 1, (B,), device=device)
    rows = torch.arange(gh, device=device).view(1, gh)
    rm = (rows >= start.view(B, 1)) & (rows < (start + n_rows).view(B, 1))           # (B, gh)
    return rm.view(B, gh, 1).expand(B, gh, gw).reshape(B, gh * gw)


def aline_dropout_mask(B: int, gh: int, gw: int, ratio: float, device) -> torch.Tensor:
    """Random full-depth columns (A-line groups) dropped (catheter / NURD-like dropout)."""
    n_cols = max(1, min(gw - 1, int(round(ratio * gw))))
    idx = torch.rand(B, gw, device=device).argsort(1)[:, :n_cols]
    cm = torch.zeros(B, gw, dtype=torch.bool, device=device)
    cm.scatter_(1, idx, True)
    return cm.view(B, 1, gw).expand(B, gh, gw).reshape(B, gh * gw)


def axial_structured_mask(B: int, gh: int, gw: int, ratio: float, device,
                          p_random=0.5, p_stripe=0.25, p_aline=0.25) -> torch.Tensor:
    """Grayscale branch: per image, choose random / depth-stripe / A-line dropout. -> (B,1,N)."""
    r = torch.rand(B, device=device)
    m_rand = random_patch_mask(B, gh, gw, ratio, device)
    m_str = depth_stripe_mask(B, gh, gw, ratio, device)
    m_al = aline_dropout_mask(B, gh, gw, ratio, device)
    tot = p_random + p_stripe + p_aline
    c1, c2 = p_random / tot, (p_random + p_stripe) / tot
    m = torch.where((r < c1).view(B, 1), m_rand, torch.where((r < c2).view(B, 1), m_str, m_al))
    return m.unsqueeze(1)


def channel_decoupled_mask(B: int, C: int, N: int, ratio: float, device,
                           ensure_one_visible: bool = False) -> torch.Tensor:
    """Pseudo-RGB branch: each (channel, patch) masked independently with prob=ratio. -> (B,C,N)."""
    m = torch.rand(B, C, N, device=device) < ratio
    if ensure_one_visible:
        all_m = m.all(1)                                   # (B,N)
        if all_m.any():
            c = torch.randint(0, C, (B, N), device=device)
            fix = torch.nn.functional.one_hot(c, C).permute(0, 2, 1).bool() & all_m.unsqueeze(1)
            m = m & ~fix
    return m


def full_channel_mask(B: int, C: int, N: int, channel: torch.Tensor, device) -> torch.Tensor:
    """Mask one whole channel per image. channel: (B,) long. -> (B,C,N)."""
    m = torch.nn.functional.one_hot(channel, C).bool().to(device)    # (B,C)
    return m.unsqueeze(-1).expand(B, C, N).clone()
