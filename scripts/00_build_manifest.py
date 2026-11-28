"""
Step 0a - index every B-scan once.  Writes data/manifest.csv (one row per B-scan).

    python scripts/00_build_manifest.py
"""
import argparse

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.data.manifest import build_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gray-root", default="data/DS_singleChannel")
    ap.add_argument("--prgb-root", default="data/DS_threeChannels")
    ap.add_argument("--aspect-labels", default="data/specimen_aspect_labels.csv")
    ap.add_argument("--specimen-labels", default="data/specimen_labels.csv")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--skip-prgb-check", action="store_true")
    a = ap.parse_args()

    df = build_manifest(resolve_path(a.gray_root), resolve_path(a.prgb_root),
                        resolve_path(a.aspect_labels), resolve_path(a.specimen_labels),
                        check_prgb=not a.skip_prgb_check)
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[manifest] {len(df)} B-scans, {df['pid'].nunique()} specimens, {df['aspect_id'].nunique()} aspects, "
          f"{df.groupby(['pid', 'aspect', 'partition']).ngroups} partitions -> {out}")
    print(df.groupby("label_aspect")["aspect_id"].nunique().rename("aspects per label").to_string())


if __name__ == "__main__":
    main()
