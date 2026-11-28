"""
PhysOCT-SSL branch models.

v1 objectives (paper draft):
    L^G = L_MAE + lambda_d L_DINO + lambda_p L_phys
    L^P = L_MAE + lambda_d L_DINO + lambda_s L_struct
          L_struct = L_dog + L_cross(G<-F,B) + 0.5 L_cross(F<-G,B) + 0.3 L_svd + 0.2 L_temp

v2 additions (all optional, switched on by a loss weight > 0, see configs/ssl/*_v2.yaml):
    L_desc   the [class] token regresses ~23 global morphometric / optical descriptors of the
             B-scan (gland crowding, size heterogeneity, orientation disorder, stroma fraction,
             attenuation heterogeneity, ...; scripts/03_precompute_descriptors.py).  The [class]
             token is what Step 2 uses, but in v1 it was trained only by DINO - every structural
             loss supervised patch tokens.  L_desc puts diagnostic architecture into the
             global embedding itself.
    L_ibot   masked patch self-distillation (iBOT): student patch tokens of the masked view
             predict the EMA teacher's patch prototypes of the full view -> semantic patch tokens
             (helps mean-pooled patch features and attention-based MIL).
    L_koleo  KoLeo spreading regulariser on the [class] embedding (DINOv2): prevents the
             low-rank, prototype-concentrated embeddings seen in v1 (gray effective rank 60/384).
    L_tube   grayscale branch only: predict the engineered F (fibrous) and G (glandular) maps
             from the grayscale B-scan -> distils the structure that made pseudo-RGB the
             stronger input into the grayscale encoder.
    L_phys   pseudo-RGB branch now also gets the physics targets on its grayscale channel B.
    L_temp   inter-B-scan continuity now available to both branches (and longer Delta).
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import augment as A
from . import masking as M
from . import targets as T
from .heads import (ColumnHead, ConvHead, DINOHead, DINOLoss, MAEDecoder, PatchDistillLoss, PixelHead,
                    RowHead, info_nce, koleo_loss, mlp, patchify)
from .vit import build_encoder


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _zero(dev):
    return torch.zeros((), device=dev)


class _SSLBase(nn.Module):
    in_ch = 1

    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        self.w = cfg["loss"]
        mc = cfg["model"]
        self.encoder = build_encoder(mc, self.in_ch)
        d = self.encoder.dim
        self.gh, self.gw, self.p = self.encoder.gh, self.encoder.gw, self.encoder.patch
        dc = cfg["dino"]
        self.dino_head = DINOHead(d, dc.get("out_dim", 4096), dc.get("hidden", 1024), dc.get("bottleneck", 256))
        self.dino_loss = DINOLoss(dc.get("out_dim", 4096), dc.get("student_temp", 0.1),
                                  dc.get("center_momentum", 0.9), dc.get("entropy_weight", 0.0))
        dec = cfg.get("mae_decoder", {})
        self.mae_dec = MAEDecoder(d, self.in_ch, self.p, self.gh, self.gw,
                                  dec.get("dim", 256), dec.get("depth", 4), dec.get("heads", 8))
        self._extra_teacher = []
        # ---- v2 heads (only created when used, so v1 checkpoints load unchanged) ---------
        if self.w.get("desc", 0) > 0:
            self.desc_head = mlp(d, 512, cfg.get("descriptors", {}).get("dim", 23), 2)
        if self.w.get("ibot", 0) > 0:
            ic = cfg.get("ibot", {})
            self.ibot_head = DINOHead(d, ic.get("out_dim", 2048), ic.get("hidden", 1024), ic.get("bottleneck", 256))
            self.ibot_loss = PatchDistillLoss(ic.get("out_dim", 2048), ic.get("student_temp", 0.1),
                                              ic.get("center_momentum", 0.9))
            self._extra_teacher.append("ibot_head")
        if self.w.get("temp", 0) > 0 and not hasattr(self, "temp_head"):
            self.temp_head = mlp(d, 512, cfg.get("temporal", {}).get("dim", 256), 2)
            self._extra_teacher.append("temp_head")

    # ---- physics heads (grayscale signal) shared by both branches -----------------------
    def _init_phys(self):
        d = self.encoder.dim
        pc = self.cfg["physics"]
        self.n_al, self.n_dep = pc.get("n_alines", 64), pc.get("n_depth", 64)
        self.phys_att = ColumnHead(d, 2, self.n_al, self.gw)        # mu(x), Lbar(x)
        self.phys_spk = ConvHead(d, 2, 3)                           # log ENL, log-contrast
        self.phys_prof = RowHead(d, 2, self.n_dep, self.gh)         # d(z), d'(z)

    def _phys_losses(self, L: torch.Tensor, tok: torch.Tensor, out: Dict) -> torch.Tensor:
        pc, w = self.cfg["physics"], self.w
        with torch.no_grad():
            t_att, t_val = T.attenuation_targets(L, self.n_al, pc)
            t_spk = T.speckle_targets(L, self.p, pc)
            t_prof = T.depth_profile_targets(L, self.n_dep)
        grid = self.encoder.tokens_to_grid(tok)
        l_att = _masked_mean(F.smooth_l1_loss(self.phys_att(grid).float(), t_att, reduction="none", beta=0.1).mean(1), t_val)
        l_spk = F.huber_loss(self.phys_spk(grid).float(), t_spk, delta=1.0)
        l_prof = F.huber_loss(self.phys_prof(grid).float(), t_prof, delta=1.0)
        out["phys_att"], out["phys_spk"], out["phys_prof"] = l_att, l_spk, l_prof
        return w.get("att", 1.0) * l_att + w.get("spk", 1.0) * l_spk + w.get("prof", 1.0) * l_prof

    # ---- teacher -----------------------------------------------------------------
    def teacher_modules(self):
        return ["encoder", "dino_head"] + self._extra_teacher

    def build_teacher(self):
        self.teacher = nn.ModuleDict({n: copy.deepcopy(getattr(self, n)) for n in self.teacher_modules()})
        for p in self.teacher.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def ema_update(self, m: float):
        for n in self.teacher_modules():
            for ps, pt in zip(getattr(self, n).parameters(), self.teacher[n].parameters()):
                pt.mul_(m).add_(ps.detach(), alpha=1 - m)

    def student_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("teacher.") and p.requires_grad]

    def _dino(self, cls_student, v1, v2, teacher_temp):
        """DINO loss; also returns the teacher's patch tokens of the weak view (for iBOT)."""
        B = v1.shape[0]
        with torch.no_grad():
            tc, ttok = self.teacher["encoder"](torch.cat([v1, v2]))
            t = self.teacher["dino_head"](tc)
        s = self.dino_head(cls_student)
        return self.dino_loss([s[:B], s[B:]], [t[:B], t[B:]], teacher_temp), ttok[:B]

    # ---- v2 terms shared by both branches ---------------------------------------------
    def _common_v2(self, batch, cls, B, tok_masked, patch_mask, t_tok, weak_fn, sched, out):
        """cls (2B,d) student [class] of [weak; strong]; tok_masked (B,N,d) student tokens of the
        masked weak view; patch_mask (B,N) bool masked patches; t_tok (B,N,d) teacher tokens."""
        w, dev = self.w, cls.device
        extra = _zero(dev)
        if w.get("desc", 0) > 0:
            out["desc"] = F.smooth_l1_loss(self.desc_head(cls[:B]).float(), batch["desc"].float(), beta=1.0)
            extra = extra + w["desc"] * out["desc"]
        if w.get("ibot", 0) > 0:
            if patch_mask.any():
                s = self.ibot_head(tok_masked[patch_mask])
                with torch.no_grad():
                    t = self.teacher["ibot_head"](t_tok[patch_mask])
                out["ibot"] = self.ibot_loss(s, t, sched["teacher_temp"])
            else:
                out["ibot"] = _zero(dev)
            extra = extra + w["ibot"] * out["ibot"]
        if w.get("koleo", 0) > 0:
            out["koleo"] = 0.5 * (koleo_loss(cls[:B]) + koleo_loss(cls[B:]))
            extra = extra + w["koleo"] * out["koleo"]
        return extra

    def _temporal(self, batch, cls_weak, weak_fn):
        cfgt = self.cfg.get("temporal", self.cfg.get("structure", {}))
        with torch.no_grad():
            nb = weak_fn(batch["x_nb"].float() / 255.0)
            tcls, _ = self.teacher["encoder"](nb)
            k = F.normalize(self.teacher["temp_head"](tcls), dim=-1)
        q = F.normalize(self.temp_head(cls_weak), dim=-1)
        return info_nce(q, k, cfgt.get("temporal_tau", cfgt.get("tau", 0.2)), batch.get("aspect_id"))


# =================================================================================== grayscale
class GrayscaleSSL(_SSLBase):
    in_ch = 1

    def __init__(self, cfg: Dict):
        super().__init__(cfg)
        self._init_phys()
        if self.w.get("tube", 0) > 0:
            tc = cfg.get("tube", {})
            self.tube_down = tc.get("target_down", 4)
            self.tube_head = PixelHead(self.encoder.dim, 2, self.p, self.tube_down, self.gh, self.gw)
        self.build_teacher()

    def losses(self, batch: Dict, sched: Dict) -> Dict[str, torch.Tensor]:
        cfg, w = self.cfg, self.w
        x = batch["x"].float() / 255.0
        B, dev = x.shape[0], x.device
        weak = lambda z: A.gray_weak(z, cfg["aug"]["weak"])
        with torch.no_grad():
            v1 = weak(x)
            v2 = A.gray_strong(x, cfg["aug"]["strong"])

        out = {}
        cls, tok = self.encoder(torch.cat([v1, v2]))
        out["dino"], t_tok = self._dino(cls, v1, v2, sched["teacher_temp"])
        phys = self._phys_losses(v1, tok[:B], out)

        # ---- axially structured masked modelling on the weak view -------------------
        mk = cfg["masking"]
        mask = M.axial_structured_mask(B, self.gh, self.gw, sched["mask_ratio"], dev,
                                       mk.get("p_random", 0.5), mk.get("p_stripe", 0.25), mk.get("p_aline", 0.25))
        _, tok_m = self.encoder(v1, chan_mask=mask)
        pred = self.mae_dec(tok_m).float()
        tgt = patchify(v1, self.p)
        if mk.get("norm_pix", True):
            mu, sd = tgt.mean(-1, keepdim=True), tgt.var(-1, keepdim=True, unbiased=False).add(1e-6).sqrt()
            tgt = (tgt - mu) / sd
        out["mae"] = _masked_mean(((pred - tgt) ** 2).mean(-1), mask.permute(0, 2, 1))

        total = w.get("mae", 1.0) * out["mae"] + w.get("dino", 1.0) * out["dino"] + w.get("phys", 0.5) * phys
        total = total + self._common_v2(batch, cls, B, tok_m, mask[:, 0], t_tok, weak, sched, out)

        if w.get("tube", 0) > 0 and "tube" in batch:     # grayscale -> engineered F/G maps
            tgt_t = F.avg_pool2d(batch["tube"].float() / 255.0, self.tube_down)
            pt = self.tube_head(tok[:B]).float()
            tc = cfg.get("tube", {})
            wpos = 1.0 + tc.get("pos_weight", 4.0) * (tgt_t > tc.get("pos_thresh", 0.25)).float()
            out["tube"] = (wpos * (pt - tgt_t).abs()).sum() / wpos.sum()
            total = total + w["tube"] * out["tube"]
        if w.get("temp", 0) > 0 and "x_nb" in batch:
            out["temp"] = self._temporal(batch, cls[:B], weak)
            total = total + w["temp"] * out["temp"]
        out["total"] = total
        return out


# =================================================================================== pseudo-RGB
class PseudoRGBSSL(_SSLBase):
    in_ch = 3

    def __init__(self, cfg: Dict):
        super().__init__(cfg)
        d = self.encoder.dim
        sc = cfg["structure"]
        self.F_, self.G_, self.B_ = sc.get("channel_F", 0), sc.get("channel_G", 1), sc.get("channel_B", 2)
        self.down = sc.get("target_down", 4)
        self.K = sc.get("dog_scales", 3)
        self.dog_head = PixelHead(d, 2 * self.K, self.p, self.down, self.gh, self.gw)
        self.crossG_head = PixelHead(d, 1, self.p, self.down, self.gh, self.gw)
        self.crossF_head = PixelHead(d, 1, self.p, self.down, self.gh, self.gw)
        self.svd_dim = sc.get("svd_dim", 128)
        self.svd_head = mlp(d, 512, self.svd_dim, 2)
        if not hasattr(self, "temp_head"):           # v1 always had a temporal head
            self.temp_head = mlp(d, 512, sc.get("temporal_dim", 256), 2)
            self._extra_teacher.append("temp_head")
        if self.w.get("phys", 0) > 0 and "physics" in cfg:
            self._init_phys()
        self.build_teacher()

    def _balanced_l1(self, pred, tgt):
        sc = self.cfg["structure"]
        wpos = 1.0 + sc.get("tube_pos_weight", 4.0) * (tgt > sc.get("tube_pos_thresh", 0.25)).to(tgt.dtype)
        return (wpos * (pred - tgt).abs()).sum() / wpos.sum()

    def losses(self, batch: Dict, sched: Dict) -> Dict[str, torch.Tensor]:
        cfg, sc, w = self.cfg, self.cfg["structure"], self.w
        x = batch["x"].float() / 255.0
        B, dev = x.shape[0], x.device
        weak = lambda z: A.prgb_weak(z, cfg["aug"]["weak"])
        with torch.no_grad():
            v1 = weak(x)
            v2 = A.prgb_strong(x, cfg["aug"]["strong"])
            t_dog = T.dog_pyramid_targets(v1, [self.F_, self.G_], self.K, sc.get("dog_sigma0", 1.0), self.down)
            t_G = T.channel_map_target(v1, self.G_, self.down)
            t_F = T.channel_map_target(v1, self.F_, self.down)

        out = {}
        cls, tok = self.encoder(torch.cat([v1, v2]))
        out["dino"], t_tok = self._dino(cls, v1, v2, sched["teacher_temp"])

        out["svd"] = (F.smooth_l1_loss(self.svd_head(cls[:B]).float(), batch["svd"].float(), beta=1.0)
                      if w.get("svd", 0.0) > 0 and "svd" in batch else _zero(dev))
        out["temp"] = self._temporal(batch, cls[:B], weak) if (w.get("temp", 0.0) > 0 and "x_nb" in batch) else _zero(dev)

        # ---- channel-decoupled masked modelling + DoG pyramids from visible context --
        mask = M.channel_decoupled_mask(B, 3, self.gh * self.gw, sched["mask_ratio"], dev)
        _, tok_m = self.encoder(v1, chan_mask=mask)
        pred = self.mae_dec(tok_m).float()
        tgt = patchify(v1, self.p)
        g = tgt[:, :, self.B_:self.B_ + 1]
        g = (g - g.mean(-1, keepdim=True)) / g.var(-1, keepdim=True, unbiased=False).add(1e-6).sqrt()
        tgt_n = tgt.clone(); tgt_n[:, :, self.B_:self.B_ + 1] = g
        wpix = torch.ones_like(tgt)
        for c in (self.F_, self.G_):
            wpix[:, :, c] += sc.get("tube_pos_weight", 4.0) * (tgt[:, :, c] > sc.get("tube_pos_thresh", 0.25)).float()
        err = (wpix * (pred - tgt_n) ** 2).sum(-1) / wpix.sum(-1)
        out["mae"] = _masked_mean(err, mask.permute(0, 2, 1))
        out["dog"] = F.l1_loss(self.dog_head(tok_m).float(), t_dog)

        # ---- cross-channel structural prediction (G fully masked / F fully masked) --
        half = B // 2
        which = torch.full((B,), self.G_, dtype=torch.long, device=dev)
        which[half:] = self.F_
        cmask = M.full_channel_mask(B, 3, self.gh * self.gw, which, dev)
        _, tok_c = self.encoder(v1, chan_mask=cmask)
        out["crossG"] = self._balanced_l1(self.crossG_head(tok_c[:half]).float(), t_G[:half]) if half > 0 else _zero(dev)
        out["crossF"] = self._balanced_l1(self.crossF_head(tok_c[half:]).float(), t_F[half:])

        struct = (w.get("dog", 1.0) * out["dog"] + w.get("crossG", 1.0) * out["crossG"]
                  + w.get("crossF", 0.5) * out["crossF"] + w.get("svd", 0.3) * out["svd"]
                  + w.get("temp", 0.2) * out["temp"])
        total = w.get("mae", 1.0) * out["mae"] + w.get("dino", 1.0) * out["dino"] + w.get("struct", 0.5) * struct
        # a patch counts as masked for iBOT when at least half of its channels are hidden
        pmask = mask.float().mean(1) >= 0.5
        total = total + self._common_v2(batch, cls, B, tok_m, pmask, t_tok, weak, sched, out)
        if w.get("phys", 0) > 0 and hasattr(self, "phys_att"):   # physics on the grayscale channel
            total = total + w["phys"] * self._phys_losses(v1[:, self.B_:self.B_ + 1], tok[:B], out)
        out["total"] = total
        return out


def build_ssl_model(cfg: Dict) -> _SSLBase:
    branch = cfg["branch"]
    if branch == "gray":
        return GrayscaleSSL(cfg)
    if branch == "prgb":
        return PseudoRGBSSL(cfg)
    raise ValueError(f"branch must be 'gray' or 'prgb', got {branch!r}")
