"""Specimen-level evaluation: ensemble over seeds, AUC with specimen-bootstrap CI, threshold metrics, DeLong test."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)


def load_run(run_dir: Path) -> pd.DataFrame:
    """All seed_<k>/predictions.csv of one run (one row per seed x aspect)."""
    files = sorted(Path(run_dir).glob("seed_*/predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no seed_*/predictions.csv under {run_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def specimen_by_seed(pred: pd.DataFrame) -> pd.DataFrame:
    """aspect rows -> one probability per (seed, specimen) = mean of its aspects (and of encoders, if several)."""
    a = pred.groupby(["seed", "pid", "aspect"], as_index=False).agg(y=("label_specimen", "first"), p=("prob", "mean"))
    return a.groupby(["seed", "pid"], as_index=False).agg(y=("y", "first"), p=("p", "mean"))


def ensemble(pred: pd.DataFrame) -> pd.DataFrame:
    """mean probability over seeds, one row per specimen (index = pid)."""
    return specimen_by_seed(pred).groupby("pid").agg(y=("y", "first"), p=("p", "mean"))


def threshold_metrics(y, p, thr: float = 0.5) -> Dict[str, float]:
    y, p = np.asarray(y, int), np.asarray(p, float)
    pr = p >= thr
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"auc": float(roc_auc_score(y, p)), "accuracy": float(accuracy_score(y, pr)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pr)),
            "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
            "ppv": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "npv": float(tn / (tn + fn)) if tn + fn else float("nan"),
            "brier": float(brier_score_loss(y, p))}


def bootstrap_auc_ci(y, p, iterations: int = 5000, seed: int = 20261022):
    y, p = np.asarray(y, int), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(iterations):
        while True:
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                break
        v.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N); out[J] = T
    return out


def delong_p(y, p1, p2) -> float:
    """Two-sided paired DeLong test of AUC(p1) == AUC(p2) on the same specimens."""
    y = np.asarray(y).astype(int)
    o = np.argsort(-y, kind="stable"); y = y[o]
    P = np.vstack([np.asarray(p1, float)[o], np.asarray(p2, float)[o]])
    m = int(y.sum()); n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in P]); ty = np.array([_midrank(r[m:]) for r in P])
    tz = np.array([_midrank(r) for r in P])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    S = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return float(2 * stats.norm.sf(abs(auc[0] - auc[1]) / np.sqrt(var))) if var > 0 else 1.0


def summarize(pred: pd.DataFrame, iterations: int = 5000) -> Dict:
    sb = specimen_by_seed(pred)
    per_seed = [roc_auc_score(g.y, g.p) for _, g in sb.groupby("seed")]
    ens = ensemble(pred)
    m = threshold_metrics(ens.y, ens.p)
    lo, hi = bootstrap_auc_ci(ens.y.values, ens.p.values, iterations)
    asp = pred.groupby(["pid", "aspect"]).agg(y=("label_aspect", "first"), p=("prob", "mean"))
    return {"n_specimens": int(len(ens)), "n_malignant": int(ens.y.sum()), "seeds": sorted(int(s) for s in sb.seed.unique()),
            "auc": m["auc"], "auc_ci95": [lo, hi],
            "auc_per_seed": [float(x) for x in per_seed], "auc_per_seed_mean": float(np.mean(per_seed)),
            "auc_per_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"),
            "aspect_auc": float(roc_auc_score(asp.y, asp.p)),
            **{k: v for k, v in m.items() if k != "auc"}}
