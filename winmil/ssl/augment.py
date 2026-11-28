"""
Batched GPU augmentations for the two SSL branches (paper Sections 4.1 and 5.1).

All functions take float tensors in [0, 1] with shape (B, C, H, W), rows = depth z,
columns = lateral x, and sample their random parameters per image.

Grayscale (log-intensity L):
    axial offset, attenuation-preserving gain (constant shift of log-intensity),
    PSF blur (axial Gaussian + optional lateral motion blur),
    speckle-realistic depth-growing noise, lateral 1-D B-spline warp.
    EXCLUDED on purpose: axial flips, aspect-ratio crops, log-space intensity jitter.

Pseudo-RGB (F = fibrous, G = glandular, B = denoised grayscale):
    independent per-channel rescale, channel dropout (at most one channel),
    lateral warp, per-channel anisotropic noise, tube-preserving bilateral smoothing.
    EXCLUDED on purpose: channel permutation/swap, hue/saturation, axial flips.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- helpers
def _u(B, lo, hi, device):
    return torch.rand(B, device=device) * (hi - lo) + lo


def _bern(B, p, device):
    return torch.rand(B, device=device) < p


def _gauss_kernels(sigma: torch.Tensor, radius: int) -> torch.Tensor:
    """sigma (B,) -> (B, 2r+1) normalised 1-D kernels; sigma<=0.05 gives a delta."""
    x = torch.arange(-radius, radius + 1, device=sigma.device, dtype=torch.float32)
    s = sigma.clamp_min(1e-3).unsqueeze(1)
    k = torch.exp(-0.5 * (x / s) ** 2)
    k = k / k.sum(1, keepdim=True)
    delta = torch.zeros_like(k); delta[:, radius] = 1.0
    return torch.where((sigma > 0.05).unsqueeze(1), k, delta)


def blur_separable(x: torch.Tensor, sigma_z: torch.Tensor, sigma_x: torch.Tensor) -> torch.Tensor:
    """Per-image anisotropic Gaussian blur. sigma_* are (B,) in pixels."""
    B, C, H, W = x.shape
    r = int(math.ceil(3 * float(max(sigma_z.max().item(), sigma_x.max().item(), 0.1))))
    r = max(1, min(r, 8))
    kz = _gauss_kernels(sigma_z, r).repeat_interleave(C, 0)       # (B*C, k)
    kx = _gauss_kernels(sigma_x, r).repeat_interleave(C, 0)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), kz.view(B * C, 1, -1, 1), groups=B * C)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), kx.view(B * C, 1, 1, -1), groups=B * C)
    return y.view(B, C, H, W)


def axial_shift(x: torch.Tensor, shift: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    """Shift each image along depth by an integer number of rows (positive = deeper)."""
    B, C, H, W = x.shape
    z = torch.arange(H, device=x.device).view(1, H) - shift.view(B, 1).long()      # source row
    valid = (z >= 0) & (z < H)
    zc = z.clamp(0, H - 1)
    idx = zc.view(B, 1, H, 1).expand(B, C, H, W)
    y = torch.gather(x, 2, idx)
    return torch.where(valid.view(B, 1, H, 1), y, torch.full_like(y, fill))


def lateral_warp(x: torch.Tensor, max_frac: float, n_ctrl: int = 6) -> torch.Tensor:
    """Smooth 1-D (cubic-spline) displacement along x only; same for every depth row."""
    B, C, H, W = x.shape
    amp = _u(B, 0.0, max_frac, x.device).view(B, 1, 1, 1)
    ctrl = (torch.rand(B, 1, 1, n_ctrl, device=x.device) * 2 - 1) * amp * 2.0     # normalised units (2 == width)
    disp = F.interpolate(ctrl, size=(1, W), mode="bicubic", align_corners=True).view(B, 1, W)
    gx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, W) + disp            # (B,1,W)
    gy = torch.linspace(-1, 1, H, device=x.device).view(1, H, 1)
    grid = torch.stack([gx.expand(B, H, W), gy.expand(B, H, W)], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def depth_noise(x: torch.Tensor, sigma0: torch.Tensor, gamma: float) -> torch.Tensor:
    """Additive noise with sigma(z) = sigma0 * (1 + gamma * z/H)."""
    B, C, H, W = x.shape
    zf = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1)
    sig = sigma0.view(B, 1, 1, 1) * (1 + gamma * zf)
    return x + torch.randn_like(x) * sig


def bilateral(x: torch.Tensor, sigma_s: float = 1.5, sigma_r: float = 0.1, radius: int = 2) -> torch.Tensor:
    """Simple edge-preserving bilateral filter on (b,1,H,W)."""
    b, c, H, W = x.shape
    k = 2 * radius + 1
    patches = F.unfold(F.pad(x, (radius,) * 4, mode="replicate"), k)               # (b, c*k*k, H*W)
    patches = patches.view(b, c, k * k, H * W)
    center = x.view(b, c, 1, H * W)
    yy, xx = torch.meshgrid(torch.arange(-radius, radius + 1, device=x.device),
                            torch.arange(-radius, radius + 1, device=x.device), indexing="ij")
    ws = torch.exp(-(yy ** 2 + xx ** 2).float() / (2 * sigma_s ** 2)).view(1, 1, k * k, 1)
    wr = torch.exp(-((patches - center) ** 2) / (2 * sigma_r ** 2))
    w = ws * wr
    return ((w * patches).sum(2) / w.sum(2).clamp_min(1e-8)).view(b, c, H, W)


# ----------------------------------------------------------------------------- grayscale
def gray_weak(x: torch.Tensor, cfg: Dict) -> torch.Tensor:
    B = x.shape[0]
    g = torch.randn(B, device=x.device).view(B, 1, 1, 1) * cfg.get("gain_sigma", 0.02)
    return (x + g).clamp(0, 1)


def gray_strong(x: torch.Tensor, cfg: Dict) -> torch.Tensor:
    B, dev = x.shape[0], x.device
    # 1) axial offset (contact variation)
    m = cfg.get("axial_offset_px", 16)
    if m > 0:
        do = _bern(B, cfg.get("axial_offset_p", 0.8), dev)
        sh = torch.randint(-m, m + 1, (B,), device=dev) * do
        x = axial_shift(x, sh, fill=cfg.get("axial_fill", 0.0))
    # 2) attenuation-preserving gain: I' = g I  <=>  L' = L + log g  (constant in log space)
    x = x + torch.randn(B, device=dev).view(B, 1, 1, 1) * cfg.get("gain_sigma", 0.05)
    # 3) PSF degradation
    sz = _u(B, 0, cfg.get("psf_sigma_z_max", 2.0), dev) * _bern(B, cfg.get("psf_p", 0.8), dev)
    sx = _u(B, 0, cfg.get("motion_sigma_x_max", 2.0), dev) * _bern(B, cfg.get("motion_p", 0.3), dev)
    if (sz > 0.05).any() or (sx > 0.05).any():
        x = blur_separable(x, sz, sx)
    # 4) speckle-realistic noise with depth-growing variance
    lo, hi = cfg.get("noise_sigma0", [0.01, 0.08])
    s0 = _u(B, lo, hi, dev) * _bern(B, cfg.get("noise_p", 0.8), dev)
    x = depth_noise(x, s0, cfg.get("noise_gamma", 1.0))
    # 5) lateral elastic warp
    if cfg.get("warp_max_frac", 0.05) > 0:
        w = _bern(B, cfg.get("warp_p", 0.5), dev)
        if w.any():
            x = torch.where(w.view(B, 1, 1, 1), lateral_warp(x, cfg["warp_max_frac"]), x)
    return x.clamp(0, 1)


# ----------------------------------------------------------------------------- pseudo-RGB
def prgb_rescale(x: torch.Tensor, a_rng, b_rng) -> torch.Tensor:
    B, C = x.shape[:2]
    a = torch.rand(B, C, 1, 1, device=x.device) * (a_rng[1] - a_rng[0]) + a_rng[0]
    b = torch.rand(B, C, 1, 1, device=x.device) * (b_rng[1] - b_rng[0]) + b_rng[0]
    return x * a + b


def prgb_weak(x: torch.Tensor, cfg: Dict) -> torch.Tensor:
    return prgb_rescale(x, cfg.get("rescale_a", [0.9, 1.1]), cfg.get("rescale_b", [-0.02, 0.02])).clamp(0, 1)


def channel_dropout(x: torch.Tensor, p: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Each channel dropped with prob p, but at most one channel per image. Returns (x, dropped (B,C) bool)."""
    B, C = x.shape[:2]
    drop = torch.rand(B, C, device=x.device) < p
    # keep at most one: choose a random one among the dropped
    score = torch.rand(B, C, device=x.device) * drop
    keep_one = F.one_hot(score.argmax(1), C).bool() & drop
    return x * (~keep_one).view(B, C, 1, 1), keep_one


def prgb_strong(x: torch.Tensor, cfg: Dict) -> torch.Tensor:
    B, C, H, W = x.shape
    dev = x.device
    tube = cfg.get("tube_channels", [0, 1])
    gray_c = cfg.get("gray_channel", 2)
    # 1) independent per-channel intensity rescale
    x = prgb_rescale(x, cfg.get("rescale_a", [0.7, 1.3]), cfg.get("rescale_b", [-0.1, 0.1]))
    # 2) tube-preserving smoothing on a subset of images (bilateral, tube channels only)
    bp = cfg.get("bilateral_p", 0.2)
    if bp > 0:
        sel = torch.nonzero(_bern(B, bp, dev)).flatten()
        if sel.numel() > 0:
            sub = x[sel][:, tube].reshape(-1, 1, H, W)
            sub = bilateral(sub, cfg.get("bilateral_sigma_s", 1.5), cfg.get("bilateral_sigma_r", 0.1))
            xt = x[sel].clone()
            xt[:, tube] = sub.view(len(sel), len(tube), H, W)
            x = x.index_copy(0, sel, xt)
    # 3) per-channel anisotropic noise: tube channels low-variance white noise,
    #    grayscale channel with the depth-growing speckle model
    lo, hi = cfg.get("tube_noise_sigma", [0.005, 0.03])
    st = torch.rand(B, len(tube), 1, 1, device=dev) * (hi - lo) + lo
    noise = torch.zeros_like(x)
    noise[:, tube] = torch.randn(B, len(tube), H, W, device=dev) * st
    x = x + noise
    glo, ghi = cfg.get("gray_noise_sigma0", [0.005, 0.04])
    xg = depth_noise(x[:, gray_c:gray_c + 1], _u(B, glo, ghi, dev), cfg.get("gray_noise_gamma", 1.0))
    x = torch.cat([x[:, :gray_c], xg, x[:, gray_c + 1:]], dim=1)
    # 4) lateral elastic warp (axial geometry untouched)
    if cfg.get("warp_max_frac", 0.05) > 0:
        w = _bern(B, cfg.get("warp_p", 0.5), dev)
        if w.any():
            x = torch.where(w.view(B, 1, 1, 1), lateral_warp(x, cfg["warp_max_frac"]), x)
    x = x.clamp(0, 1)
    # 5) channel dropout (at most one channel)
    x, _ = channel_dropout(x, cfg.get("channel_dropout_p", 0.15))
    return x
