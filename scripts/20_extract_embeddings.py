"""
Step 2 - embed every B-scan with a pre-trained encoder (frozen teacher, [CLS] token).

    bags/<name>/embeddings.npy   (N, 384) float16, row i = manifest row i
    bags/<name>/manifest.csv     the manifest used (pid, aspect, frame, labels, ...)
    bags/<name>/info.json

    python scripts/20_extract_embeddings.py --run runs/ssl/gray_physssl_v2     # -> bags/gray_physssl_v2_cls
    python scripts/20_extract_embeddings.py --run runs/ssl/prgb_structssl_v1   # -> bags/prgb_structssl_v1_cls

Default name = <run name>_<pool>; configs/mil/final.yaml expects the two names above.
"""
import argparse
import json
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import _path  # noqa: F401
from winmil.config import load_config, resolve_path
from winmil.data.bscan_dataset import BScanDataset
from winmil.data.manifest import load_manifest
from winmil.ssl.vit import build_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="SSL run folder, e.g. runs/ssl/gray_physssl_v1")
    ap.add_argument("--ckpt", default="encoder_final.pth", help="relative to --run")
    ap.add_argument("--which", choices=["teacher", "student"], default="teacher",
                    help="DINO-style: the EMA teacher is usually the better feature extractor")
    ap.add_argument("--pool", choices=["cls", "mean", "cls_mean"], default="cls")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--source", default=None, help="png | memmap (default: as in the run config)")
    a = ap.parse_args()

    run = resolve_path(a.run)
    cfg = load_config(run / "config.yaml")
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    enc = build_encoder(ck["model_cfg"], ck["in_ch"])
    enc.load_state_dict(ck[a.which])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = enc.to(dev).eval()

    branch = ck["branch"]
    dc = cfg["data"]
    manifest = load_manifest(resolve_path(dc["manifest"]))
    source = a.source or dc.get("source", "png")
    memmap = resolve_path(dc["memmap_gray" if branch == "gray" else "memmap_prgb"]) if source == "memmap" else None
    root = resolve_path(dc["gray_root"] if branch == "gray" else dc["prgb_root"])
    ds = BScanDataset(manifest, branch, root, source=source, memmap_path=memmap)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True)

    name = a.name or f"{cfg['name']}_{a.pool}"
    out = resolve_path("bags") / name
    out.mkdir(parents=True, exist_ok=True)
    D = enc.dim * (2 if a.pool == "cls_mean" else 1)
    E = np.lib.format.open_memmap(out / "embeddings.npy", mode="w+", dtype=np.float16, shape=(len(ds), D))
    t0 = time.time()
    use_amp = dev.type == "cuda"
    with torch.no_grad():
        for b in tqdm(dl, desc=f"extract {name}"):
            x = b["x"].to(dev, non_blocking=True).float() / 255.0
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                z = enc.embed(x, a.pool)
            E[b["row"].numpy()] = z.float().cpu().numpy().astype(np.float16)
    E.flush(); del E
    shutil.copy(resolve_path(dc["manifest"]), out / "manifest.csv")
    info = {"branch": branch, "ssl_run": str(run), "ckpt": a.ckpt, "which": a.which, "pool": a.pool,
            "dim": D, "n": len(ds), "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"[extract] {len(ds)} x {D} -> {out}")


if __name__ == "__main__":
    main()
