"""
On-the-fly self-supervision targets, computed from the (weak) input view itself.
No labels are used anywhere in this file.

Grayscale branch (paper Section 4.3) - input L (B,1,H,W) log-intensity in [0,1]:
    attenuation_targets   per A-line-group robust Beer-Lambert fit  L(z) = L0 - 2 mu z
    speckle_targets       per-patch log ENL (fully developed speckle) and log-contrast
    depth_profile_targets axial mean profile d(z) and its gradient

Pseudo-RGB branch (paper Section 5.3) - input C (B,3,H,W) = [F, G, B]:
    dog_pyramid_targets   multi-scale DoG response pyramids of the tube channels
    channel_map_target    a single channel, down-sampled (cross-channel prediction)
    (the SVD background target is precomputed: scripts/02_precompute_svd_targets.py)
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def gaussian_blur(x: torch.Tensor, sigma: float, max_radius: int = 24) -> torch.Tensor:
    """Isotropic Gaussian blur, same sigma for the whole batch. x (B,C,H,W)."""
    if sigma <= 0:
        return x
    r = int(min(max_radius, math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    y = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return y


def _smooth_z(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian smoothing along dim=-2 (depth) of (B,1,H,K)."""
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2); k = k / k.sum()
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


# ============================================================================ grayscale
@torch.no_grad()
def attenuation_targets(L: torch.Tensor, n_alines: int, cfg: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Robust per-A-line-group fit of L(z) = L0 - 2*mu*z over the viable tissue band.
    Returns tgt (B, 2, n_alines) = [mu * H, Lbar] and valid (B, n_alines) bool.
    """
    B, _, H, W = L.shape
    Lc = F.adaptive_avg_pool2d(L, (H, n_alines))                      # average neighbouring A-lines
    Ls = _smooth_z(Lc, cfg.get("smooth_sigma", 2.0))[:, 0]           # (B,H,K)
    colmax = Ls.amax(1, keepdim=True)                                # (B,1,K)
    above = Ls > cfg.get("surface_frac", 0.5) * colmax
    zs = above.float().argmax(1)                                     # first index above threshold (B,K)
    z = torch.arange(H, device=L.device, dtype=L.dtype).view(1, H, 1)
    skip, band = cfg.get("band_skip_px", 4), cfg.get("band_len_px", 48)
    w = ((z >= (zs + skip).unsqueeze(1)) & (z < (zs + skip + band).unsqueeze(1))).to(L.dtype)
    y = Lc[:, 0]                                                     # unsmoothed values for the fit
    for _ in range(1 + cfg.get("huber_iters", 2)):
        sw = w.sum(1, keepdim=True).clamp_min(1)
        zb = (w * z).sum(1, keepdim=True) / sw
        yb = (w * y).sum(1, keepdim=True) / sw
        cov = (w * (z - zb) * (y - yb)).sum(1, keepdim=True)
        var = (w * (z - zb) ** 2).sum(1, keepdim=True).clamp_min(1e-6)
        slope = cov / var
        res = (y - (yb + slope * (z - zb))).abs()
        scale = 1.4826 * (w * res).sum(1, keepdim=True) / sw + 1e-6
        hub = (1.345 * scale / res.clamp_min(1e-6)).clamp(max=1.0)
        band_mask = (w > 0).to(L.dtype)
        w = band_mask * hub
    mu = (-slope / 2.0) * H                                          # attenuation per full depth
    tgt = torch.cat([mu, yb], dim=1)                                 # (B,2,K)
    npts = (w > 0).sum(1)
    valid = (npts >= cfg.get("min_points", 12)) & (colmax[:, 0] > cfg.get("tissue_min", 0.15))
    return tgt, valid


@torch.no_grad()
def speckle_targets(L: torch.Tensor, patch: int, cfg: Dict) -> torch.Tensor:
    """Per-patch [log ENL, log-contrast] maps, (B,2,gh,gw). ENL = mu_I^2 / sigma_I^2 in intensity space."""
    k = math.log(10.0) / 10.0 * cfg.get("dynamic_range_db", 40.0)    # log-intensity -> intensity
    I = torch.exp(k * (L - 1.0))
    mI = F.avg_pool2d(I, patch)
    vI = (F.avg_pool2d(I * I, patch) - mI ** 2).clamp_min(1e-10)
    enl = torch.log(mI ** 2 / vI + 1e-6)
    mL = F.avg_pool2d(L, patch)
    sL = (F.avg_pool2d(L * L, patch) - mL ** 2).clamp_min(0).sqrt()
    return torch.cat([enl, sL * cfg.get("contrast_scale", 10.0)], dim=1)


@torch.no_grad()
def depth_profile_targets(L: torch.Tensor, n_depth: int) -> torch.Tensor:
    """Axial mean profile d(z) and gradient d'(z) on n_depth bins, (B,2,n_depth)."""
    d = F.adaptive_avg_pool1d(L.mean(-1), n_depth)                   # (B,1,n_depth)
    g = torch.gradient(d, dim=-1)[0] * (n_depth / 8.0)               # gradient wrt depth, O(1) scale
    return torch.cat([d, g], dim=1)


# ============================================================================ pseudo-RGB
@torch.no_grad()
def dog_pyramid_targets(C: torch.Tensor, channels, n_scales: int, sigma0: float, down: int) -> torch.Tensor:
    """
    Re-applied multi-level DoG on the tube channels.  D_k = G(s_k)*c - G(2 s_k)*c, s_k = sigma0 * 2^k.
    Each response is standardised per image so the target captures tubular *structure*,
    not intensity scale.  Returns (B, len(channels)*n_scales, H/down, W/down).
    """
    x = C[:, channels]
    outs = []
    for kk in range(n_scales):
        s = sigma0 * (2 ** kk)
        d = gaussian_blur(x, s) - gaussian_blur(x, 2 * s)
        d = (d - d.mean((2, 3), keepdim=True)) / (d.std((2, 3), keepdim=True) + 1e-4)
        outs.append(d)
    D = torch.stack(outs, 2).flatten(1, 2)                           # (B, Cc*K, H, W) ordered by channel then scale
    return F.avg_pool2d(D, down) if down > 1 else D


@torch.no_grad()
def channel_map_target(C: torch.Tensor, channel: int, down: int) -> torch.Tensor:
    x = C[:, channel:channel + 1]
    return F.avg_pool2d(x, down) if down > 1 else x
