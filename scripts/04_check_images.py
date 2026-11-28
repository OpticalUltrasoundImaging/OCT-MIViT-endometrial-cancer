"""
Scan every PNG of both image trees and list the unreadable / truncated ones.

    python scripts/04_check_images.py --workers 8
    -> data/cache/corrupt_images.txt   (one path per line)

Typical cause: an interrupted copy between machines or drives. Re-copy only the listed files
from the original location, e.g. with rsync:
    rsync -av --files-from=<(sed 's#^data/##' data/cache/corrupt_images.txt) SRC/data/ data/
"""
import argparse
from multiprocessing import Pool

from tqdm import tqdm

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.data.bscan_dataset import _read_png
from winmil.data.manifest import load_manifest


def _check(args):
    path, ch = args
    try:
        a = _read_png(path, ch, retries=1)
        if a.shape[1:] != (128, 256):
            return f"{path}\tunexpected shape {a.shape}"
        return None
    except Exception as e:
        return f"{path}\t{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = load_manifest(resolve_path(a.manifest))
    jobs = [(resolve_path("data/DS_singleChannel") / r, 1) for r in df["rel_path"]] + \
           [(resolve_path("data/DS_threeChannels") / r, 3) for r in df["rel_path"]]
    bad = []
    with Pool(a.workers) as pool:
        for res in tqdm(pool.imap_unordered(_check, jobs, chunksize=512), total=len(jobs), desc="checking"):
            if res:
                bad.append(res)
    out = resolve_path("data/cache/corrupt_images.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = str(resolve_path(".")) + "/"
    out.write_text("".join(b.split("\t")[0].replace(root, "") + "\n" for b in bad))
    print(f"[check] {len(jobs)} images checked, {len(bad)} unreadable -> {out}")
    for b in bad[:20]:
        print("   ", b)


if __name__ == "__main__":
    main()
