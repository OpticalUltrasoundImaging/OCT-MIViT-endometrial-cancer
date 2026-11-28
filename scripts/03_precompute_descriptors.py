"""
Step 0d - global morphometric / optical descriptors for every B-scan (no labels used).

Writes
    data/cache/descriptors.npy        (N, K) z-scored targets for the SSL v2 L_desc loss
    data/cache/descriptors_raw.npy    (N, K) raw values
    data/cache/descriptors.json       names + normalisation
    bags/descriptors_v1/              the same z-scores as an "embedding set" (hand-crafted feature baseline)

    python scripts/03_precompute_descriptors.py --workers 8
"""
import argparse
import json
import shutil
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.data.bscan_dataset import _read_png
from winmil.data.descriptors import DESCRIPTOR_NAMES, LOG_COLS, compute_descriptors, standardize
from winmil.data.manifest import load_manifest

_G = {}


def _init(gray_root, prgb_root, rel):
    _G.update(gray=gray_root, prgb=prgb_root, rel=rel)


def _job(i):
    try:
        g = _read_png(_G["gray"] / _G["rel"][i], 1)[0]
        c = _read_png(_G["prgb"] / _G["rel"][i], 3)
        return i, compute_descriptors(g, c), None
    except Exception as e:          # corrupt PNG etc.: keep going, impute afterwards
        return i, None, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--gray-root", default="data/DS_singleChannel")
    ap.add_argument("--prgb-root", default="data/DS_threeChannels")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    df = load_manifest(resolve_path(a.manifest))
    rel = df["rel_path"].tolist()
    raw = np.full((len(df), len(DESCRIPTOR_NAMES)), np.nan, np.float32)
    bad = []
    with Pool(a.workers, initializer=_init,
              initargs=(resolve_path(a.gray_root), resolve_path(a.prgb_root), rel)) as pool:
        for i, d, err in tqdm(pool.imap_unordered(_job, range(len(df)), chunksize=256), total=len(df), desc="descriptors"):
            if d is None:
                bad.append((i, rel[i], err))
            else:
                raw[i] = d

    if bad:
        # impute each failed B-scan with the mean of its own volume (aspect)
        aid = df["aspect_id"].values
        for i, _, _ in bad:
            same = (aid == aid[i]) & ~np.isnan(raw[:, 0])
            raw[i] = np.nanmean(raw[same], 0) if same.any() else np.nanmean(raw, 0)
        rep_path = resolve_path("data/cache/bad_files.txt")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text("\n".join(f"{i}\t{r}\t{e}" for i, r, e in bad) + "\n")
        print(f"[desc] WARNING: {len(bad)} B-scan(s) could not be read; imputed with their volume mean. "
              f"List: {rep_path}  (re-copy them, then re-run this script)")

    z, mu, sd = standardize(raw)
    cache = resolve_path("data/cache")
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "descriptors_raw.npy", raw)
    np.save(cache / "descriptors.npy", z)
    (cache / "descriptors.json").write_text(json.dumps(
        {"names": DESCRIPTOR_NAMES, "log_cols": sorted(LOG_COLS), "mean": mu.tolist(), "std": sd.tolist()}, indent=2))

    out = resolve_path("bags/descriptors_v1")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", z.astype(np.float16))
    shutil.copy(resolve_path(a.manifest), out / "manifest.csv")
    (out / "info.json").write_text(json.dumps({"branch": "handcrafted", "names": DESCRIPTOR_NAMES,
                                               "dim": len(DESCRIPTOR_NAMES), "n": len(df)}, indent=2))
    print(f"[desc] {raw.shape} -> {cache / 'descriptors.npy'} and {out}")


if __name__ == "__main__":   # Windows multiprocessing needs this guard
    main()
