"""
Step 0c - SVD background-subspace targets for the pseudo-RGB branch (L_svd).

Pseudo-RGB synthesis removed the leading singular components of the 21-B-scan neighbourhood
stack (slowly varying background).  For every B-scan k we rebuild that stack from its
neighbours (|frame - k| <= half_window) of the grayscale B-scans, take the rank-r SVD
background of B-scan k,  bg_k = e_k^T V_r V_r^T S,  and store it as an 8 x 16 map (128 values,
standardised per dimension).  The SSL head regresses this vector from the [class] token.

NOTE: the original synthesis used the full-resolution raw volume; here we approximate it
from the exported grayscale PNGs (computed at 1/4 resolution), which is all that is needed
for a background regression target.

    python scripts/02_precompute_svd_targets.py
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.data.bscan_dataset import _read_png
from winmil.data.manifest import load_manifest


def pool(a, f):
    n, H, W = a.shape
    return a.reshape(n, H // f, f, W // f, f).mean((2, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--gray-root", default="data/DS_singleChannel")
    ap.add_argument("--memmap", default="data/cache/gray_u8.npy", help="used if it exists (faster)")
    ap.add_argument("--half-window", type=int, default=10, help="21-B-scan neighbourhood = +-10 frames")
    ap.add_argument("--rank", type=int, default=1, help="number of background singular components")
    ap.add_argument("--work-down", type=int, default=4, help="SVD computed at 1/4 resolution (32 x 64)")
    ap.add_argument("--grid", type=int, nargs=2, default=[8, 16], help="output map size -> svd_dim = 8*16 = 128")
    ap.add_argument("--out", default="data/cache/svd_targets.npy")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    df = load_manifest(resolve_path(a.manifest))
    mm_path = resolve_path(a.memmap)
    mm = np.load(mm_path, mmap_mode="r") if mm_path.exists() else None
    root = resolve_path(a.gray_root)
    out = np.zeros((len(df), a.grid[0] * a.grid[1]), np.float32)

    def load_rows(rows):
        if mm is not None:
            return np.asarray(mm[rows[0]:rows[-1] + 1, 0], dtype=np.float32) / 255.0
        with ThreadPoolExecutor(a.workers) as ex:
            imgs = list(ex.map(lambda r: _read_png(root / df["rel_path"].iat[r], 1)[0], rows))
        return np.stack(imgs).astype(np.float32) / 255.0

    for aid, g in tqdm(df.groupby("aspect_id", sort=True), desc="aspects"):
        rows = g["row"].values
        frames = g["frame"].values
        imgs = load_rows(rows)                                   # (n, 128, 256)
        Xs = pool(imgs, a.work_down)                             # (n, 32, 64)
        n, h, w = Xs.shape
        X = Xs.reshape(n, -1).astype(np.float64)
        G = X @ X.T                                              # Gram of the whole aspect
        lo = np.searchsorted(frames, frames - a.half_window, side="left")
        hi = np.searchsorted(frames, frames + a.half_window, side="right")
        fh, fw = h // a.grid[0], w // a.grid[1]
        for i in range(n):
            idx = np.arange(lo[i], hi[i])
            Gw = G[np.ix_(idx, idx)]
            evals, evecs = np.linalg.eigh(Gw)                    # ascending
            V = evecs[:, -min(a.rank, len(idx)):]                # (k, r) left singular vectors of the stack
            coef = V @ V[i - lo[i]]                              # e_k^T V V^T
            bg = (coef @ X[idx]).reshape(h, w)
            out[rows[i]] = bg.reshape(a.grid[0], fh, a.grid[1], fw).mean((1, 3)).ravel()

    mu, sd = out.mean(0), out.std(0) + 1e-6
    z = ((out - mu) / sd).astype(np.float16)
    p = resolve_path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, z)
    with open(p.with_suffix(".json"), "w") as f:
        json.dump({"mean": mu.tolist(), "std": sd.tolist(), "half_window": a.half_window, "rank": a.rank,
                   "grid": a.grid, "work_down": a.work_down}, f)
    print(f"[svd] wrote {p}  shape={z.shape}")


if __name__ == "__main__":
    main()
