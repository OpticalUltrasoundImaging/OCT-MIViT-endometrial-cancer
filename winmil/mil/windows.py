"""
Embeddings -> window instances.

Each B-scan has one embedding per encoder (bags/<set>/embeddings.npy, row i = manifest row i).
The embeddings of the requested sets are concatenated per B-scan (early fusion: 384 + 384 = 768-d), the B-scans of
each aspect are sorted along the pull-back (frame), and every window of W consecutive B-scans (stride S) is replaced
by its mean embedding.  One aspect = one bag of windows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import resolve_path


def load_embeddings(set_names: Sequence[str], bags_root: str = "bags"):
    """(N_bscans, sum D) float32 and the shared manifest; refuses sets extracted with different manifests."""
    mats, manifest = [], None
    for name in set_names:
        d = resolve_path(bags_root) / name
        if not (d / "embeddings.npy").exists():
            raise FileNotFoundError(f"{d / 'embeddings.npy'} not found - run scripts/20_extract_embeddings.py first")
        m = pd.read_csv(d / "manifest.csv")
        if manifest is None:
            manifest = m
        elif len(m) != len(manifest) or not (m["rel_path"].values == manifest["rel_path"].values).all():
            raise RuntimeError(f"embedding set '{name}' was extracted with a different manifest; re-extract it")
        mats.append(np.load(d / "embeddings.npy").astype(np.float32))
    X = np.concatenate(mats, axis=1) if len(mats) > 1 else mats[0]
    return X, manifest


@dataclass
class Aspect:
    pid: int
    aspect: str
    label_aspect: int
    label_specimen: int
    windows: np.ndarray                    # (K, D) mean embedding of each window
    spans: List[Tuple[int, int]]           # (first frame, last frame) of each window


def window_starts(n: int, window: int, stride: int) -> List[int]:
    starts = list(range(0, max(1, n - window + 1), stride))
    if starts[-1] + window < n:            # cover the end of the pull-back
        starts.append(n - window)
    return starts


def build_aspects(X: np.ndarray, manifest: pd.DataFrame, window: int, stride: int) -> List[Aspect]:
    out = []
    for (pid, asp), g in manifest.groupby(["pid", "aspect"], sort=True):
        g = g.sort_values("frame")
        r, fr = X[g["row"].values], g["frame"].values
        starts = window_starts(len(r), window, stride)
        W = np.stack([r[s:s + window].mean(0) for s in starts])
        spans = [(int(fr[s]), int(fr[min(s + window, len(r)) - 1])) for s in starts]
        out.append(Aspect(int(pid), str(asp), int(g["label_aspect"].iat[0]), int(g["label_specimen"].iat[0]), W, spans))
    return out
