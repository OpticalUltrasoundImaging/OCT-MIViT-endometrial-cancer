"""
SSL pre-training loop shared by both branches.

Features: cosine LR with warm-up, EMA teacher (cosine momentum), DINO teacher
temperature warm-up, mask-ratio ramp (30% -> 60% over the first 50 epochs by
default), bf16/fp16 autocast, gradient clipping, automatic resume from
checkpoints/last.pth, per-epoch CSV log and encoder snapshots.
"""
from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..config import dump_config, resolve_path
from ..diskspace import check_free_space
from ..data.bscan_dataset import BScanDataset, worker_init_fn
from ..data.manifest import load_manifest
from .models import build_ssl_model


def cosine(start, end, t, T):
    if T <= 0:
        return end
    t = min(max(t, 0), T)
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * t / T))


def make_schedules(cfg, steps_per_epoch):
    tc = cfg["train"]
    E = tc["epochs"]
    total = E * steps_per_epoch
    warm = tc.get("warmup_epochs", 10) * steps_per_epoch
    lr = tc["lr"] * tc["batch_size"] / 256.0 if tc.get("scale_lr", True) else tc["lr"]
    min_lr = tc.get("min_lr", 1e-6)

    def lr_at(it):
        if it < warm:
            return lr * (it + 1) / warm
        return cosine(lr, min_lr, it - warm, total - warm)

    def mom_at(it):
        return cosine(cfg["dino"].get("momentum_start", 0.996), cfg["dino"].get("momentum_end", 1.0), it, total)

    def ttemp_at(ep):
        d = cfg["dino"]
        w = d.get("teacher_temp_warmup_epochs", 30)
        t0, t1 = d.get("warmup_teacher_temp", 0.04), d.get("teacher_temp", 0.07)
        return t0 + (t1 - t0) * min(1.0, ep / max(w, 1))

    def mask_at(ep):
        m = cfg["masking"]
        r0, r1, R = m.get("ratio_start", 0.3), m.get("ratio_end", 0.6), m.get("ramp_epochs", 50)
        return r0 + (r1 - r0) * min(1.0, ep / max(R, 1))

    return lr_at, mom_at, ttemp_at, mask_at


def _param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if n.startswith("teacher.") or not p.requires_grad:
            continue
        (no_decay if (p.ndim <= 1 or n.endswith("token") or "pos" in n) else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


class ResumableEpochSampler(Sampler):
    """Random subset/permutation that is a deterministic function of (seed, epoch), so a run
    that crashed in the middle of an epoch can skip exactly the batches it already trained on."""

    def __init__(self, n_items: int, num_samples: int, seed: int = 0):
        self.n, self.num_samples, self.seed = n_items, num_samples, seed
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip_samples: int = 0):
        self.epoch, self.skip = epoch, skip_samples

    def _order(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return torch.randperm(self.n, generator=g)[: self.num_samples]

    def __iter__(self):
        return iter(self._order()[self.skip:].tolist())

    def __len__(self):
        return self.num_samples - self.skip


def build_loader(cfg, manifest):
    dc, tc = cfg["data"], cfg["train"]
    branch = cfg["branch"]
    root = resolve_path(dc["gray_root"] if branch == "gray" else dc["prgb_root"])
    memmap = dc.get("memmap_gray" if branch == "gray" else "memmap_prgb")
    with_nb = cfg["loss"].get("temp", 0) > 0          # inter-B-scan continuity (both branches)
    svd = None
    if branch == "prgb" and cfg["loss"].get("svd", 0) > 0:
        svd = resolve_path(dc["svd_targets"])
        if not Path(svd).exists():
            raise FileNotFoundError(
                f"SVD targets not found at {svd}.\nRun: python scripts/02_precompute_svd_targets.py "
                f"--config {cfg['_meta_']['config_path']}\nor set loss.svd: 0 to disable the SVD term.")
    L = cfg["loss"]
    desc = None
    if L.get("desc", 0) > 0:
        desc = resolve_path(dc.get("desc_targets", "data/cache/descriptors.npy"))
        if not Path(desc).exists():
            raise FileNotFoundError(f"Descriptor targets not found at {desc}.\n"
                                    "Run: python scripts/03_precompute_descriptors.py   (or set loss.desc: 0)")
    tube_root = tube_mm = None
    if branch == "gray" and L.get("tube", 0) > 0:      # grayscale branch learns to predict the F/G tube maps
        tube_root = resolve_path(dc["prgb_root"])
        tube_mm = resolve_path(dc["memmap_prgb"]) if dc.get("source") == "memmap" else None
    ds = BScanDataset(manifest, branch, root, source=dc.get("source", "png"),
                      memmap_path=resolve_path(memmap) if (dc.get("source") == "memmap" and memmap) else None,
                      with_neighbour=with_nb, neighbour_max_frames=(cfg.get("temporal") or {}).get("max_frames") or cfg.get("structure", {}).get("temporal_max_frames", 10),
                      svd_targets=svd, desc_targets=desc, tube_root=tube_root, tube_memmap=tube_mm)
    n_per_epoch = dc.get("images_per_epoch") or len(ds)
    sampler = ResumableEpochSampler(len(ds), min(int(n_per_epoch), len(ds)), cfg.get("seed", 0))
    nw = tc.get("num_workers", 6)
    # pin_memory=False by default: on Windows a GPU fault/driver reset surfaces inside the pinned-memory
    # allocator as an uncatchable C++ abort; the speed cost for 128x256 images is negligible.
    dl = DataLoader(ds, batch_size=tc["batch_size"], sampler=sampler, num_workers=nw,
                    pin_memory=bool(tc.get("pin_memory", False)), drop_last=True, worker_init_fn=worker_init_fn,
                    persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
    return ds, dl, sampler


def train_ssl(cfg: Dict):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed); np.random.seed(seed)

    run_dir = resolve_path(cfg["output_root"]) / cfg["name"]
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(resolve_path(cfg["data"]["manifest"]))
    aspect_ids = torch.as_tensor(manifest["aspect_id"].values, dtype=torch.long)
    ds, dl, sampler = build_loader(cfg, manifest)
    steps = sampler.num_samples // cfg["train"]["batch_size"]   # fixed, independent of a mid-epoch resume
    if steps == 0:
        raise RuntimeError("Batch size larger than the dataset; lower train.batch_size")

    model = build_ssl_model(cfg).to(device)
    n_par = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    print(f"[ssl] branch={cfg['branch']}  encoder params={n_par:.1f}M  images/epoch={steps * cfg['train']['batch_size']}"
          f"  steps/epoch={steps}  device={device}")

    tc = cfg["train"]
    opt = torch.optim.AdamW(_param_groups(model, tc.get("weight_decay", 0.04)), lr=tc["lr"], betas=(0.9, 0.95))
    amp = tc.get("amp", "bf16")
    if device.type != "cuda":
        amp = "none"
    if amp == "bf16" and not torch.cuda.is_bf16_supported():
        amp = "fp16"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))

    lr_at, mom_at, ttemp_at, mask_at = make_schedules(cfg, steps)

    start_epoch, start_step, carry = 0, 0, None
    last = ckpt_dir / "last.pth"
    if tc.get("resume", True) and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        done_steps = ck.get("step", steps)          # older checkpoints were end-of-epoch only
        if done_steps >= steps:
            start_epoch = ck["epoch"] + 1
        else:                                       # crashed in the middle of an epoch
            start_epoch, start_step, carry = ck["epoch"], done_steps, ck.get("partial")
        print(f"[ssl] resumed from {last} at epoch {start_epoch + 1}, step {start_step}/{steps}")
        del ck

    def save_last(ep, step, partial=None):
        check_free_space(ckpt_dir, min_gb=2.0, what="saving a checkpoint (~0.5 GB)")
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": ep, "step": step, "partial": partial, "cfg": cfg}
        torch.save(state, ckpt_dir / "last.tmp")
        os.replace(ckpt_dir / "last.tmp", last)     # atomic: a crash never leaves a half-written last.pth

    ckpt_every = int(tc.get("checkpoint_every_steps", 0) or 0)

    log_path = run_dir / "train_log.csv"
    E = tc["epochs"]
    bad_steps = 0
    for ep in range(start_epoch, E):
        model.train()
        sched = {"teacher_temp": ttemp_at(ep), "mask_ratio": mask_at(ep)}
        sums: Dict[str, float] = {}
        n, prev_sec = 0, 0.0
        first = start_step if ep == start_epoch else 0
        if first and carry:
            sums, n, prev_sec = dict(carry["sums"]), carry["n"], carry["sec"]
        sampler.set_epoch(ep, first * tc["batch_size"])
        t0 = time.time()
        for j, batch in enumerate(dl):
            i = first + j
            it = ep * steps + i
            lr = lr_at(it)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            batch["aspect_id"] = aspect_ids[batch["row"].cpu()].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                losses = model.losses(batch, sched)
            loss = losses["total"]
            if not torch.isfinite(loss):
                bad_steps += 1
                print(f"[ssl] non-finite loss at epoch {ep} step {i} ({bad_steps} so far) -> step skipped")
                opt.zero_grad(set_to_none=True)
                if bad_steps > 50:
                    raise RuntimeError("Too many non-finite losses; lower lr or switch amp to 'none'")
                continue

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if tc.get("clip_grad", 3.0):
                torch.nn.utils.clip_grad_norm_(model.student_parameters(), tc.get("clip_grad", 3.0))
            if ep < cfg["dino"].get("freeze_last_layer_epochs", 1):
                model.dino_head.last_v.grad = None
            scaler.step(opt)
            scaler.update()
            model.ema_update(mom_at(it))

            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
            if (i + 1) % tc.get("log_every", 50) == 0:
                msg = "  ".join(f"{k}={sums[k] / n:.4f}" for k in sorted(sums))
                rate = (j + 1) * tc["batch_size"] / (time.time() - t0)
                print(f"[ep {ep + 1:03d}/{E} it {i + 1:05d}/{steps}] lr={lr:.2e} mask={sched['mask_ratio']:.2f} "
                      f"{rate:.0f} img/s  {msg}", flush=True)
            if ckpt_every and (i + 1) % ckpt_every == 0 and i + 1 < steps:
                save_last(ep, i + 1, {"sums": sums, "n": n, "sec": prev_sec + time.time() - t0})

        # ---- end of epoch -------------------------------------------------------------
        row = {"epoch": ep + 1, "lr": lr_at((ep + 1) * steps - 1), "mask_ratio": sched["mask_ratio"],
               "teacher_temp": sched["teacher_temp"], "sec": round(prev_sec + time.time() - t0, 1)}
        row.update({k: sums[k] / max(n, 1) for k in sorted(sums)})
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                wr.writeheader()
            wr.writerow(row)
        print(f"[ssl] epoch {ep + 1}/{E} done in {row['sec']}s  total={row.get('total', float('nan')):.4f}")

        save_last(ep, steps)
        if (ep + 1) % tc.get("save_every", 10) == 0 or ep + 1 == E:
            save_encoders(model, cfg, ckpt_dir / f"encoder_ep{ep + 1:03d}.pth")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_encoders(model, cfg, run_dir / "encoder_final.pth")
    print(f"[ssl] finished. Encoder weights: {run_dir / 'encoder_final.pth'}")
    return run_dir


def save_encoders(model, cfg, path):
    torch.save({"student": model.encoder.state_dict(),
                "teacher": model.teacher["encoder"].state_dict(),
                "branch": cfg["branch"], "in_ch": model.in_ch, "model_cfg": cfg["model"]}, path)
