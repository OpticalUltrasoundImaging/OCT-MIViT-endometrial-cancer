"""
Step 0b (optional, recommended on Windows) - pack all PNGs into uint8 .npy memmaps so SSL
training does not open 225k small files per epoch.

    python scripts/01_pack_cache.py --modality gray      # ~7.4 GB
    python scripts/01_pack_cache.py --modality prgb      # ~22 GB
    then set  data.source: memmap  in configs/ssl/base.yaml
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.data.bscan_dataset import CHANNELS, _read_png
from winmil.data.manifest import load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["gray", "prgb", "both"], default="both")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = load_manifest(resolve_path(a.manifest))
    mods = ["gray", "prgb"] if a.modality == "both" else [a.modality]
    for mod in mods:
        root = resolve_path("data/DS_singleChannel" if mod == "gray" else "data/DS_threeChannels")
        out = resolve_path(f"data/cache/{mod}_u8.npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        C = CHANNELS[mod]
        first = _read_png(root / df["rel_path"].iat[0], C)
        mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(df),) + first.shape)
        paths = [root / p for p in df["rel_path"]]

        def job(i):
            mm[i] = _read_png(paths[i], C)

        chunk = 2048
        with ThreadPoolExecutor(a.workers) as ex:
            for s in tqdm(range(0, len(df), chunk), desc=f"pack {mod}"):
                list(ex.map(job, range(s, min(s + chunk, len(df)))))
        mm.flush()
        del mm
        print(f"[cache] wrote {out}")


if __name__ == "__main__":
    main()
