"""
Table III multiplicity correction: Westfall-Young step-down max-T over the ten baseline comparisons.

Each comparison is WinMIL-OCT vs. one baseline on the same 57 specimens (seed-averaged specimen probabilities).
Statistic: T_j = (AUC_final - AUC_j) / SE_j, with SE_j from the paired DeLong covariance (two-sided, |T|).
Null distribution: specimen bootstrap (resample 57 specimens with replacement, both classes required); in each
resample T*_j = (d*_j - d_j) / SE*_j (centred on the observed difference, studentized by the resample's DeLong SE);
the maximum of |T*_j| over the comparisons still in the step-down set is recorded.
Step-down: order |T_j| decreasing; p_(i) = P(max_{k >= i} |T*_(k)| >= |T_(i)|), made monotone.
Holm-adjusted DeLong p-values are reported alongside for comparison.

    python scripts/41_maxT_baselines.py \
        --final runs/winmil/final_W32_concat_BRAU \
        --baselines ../Fresh_Codebase_Iq/runs/baselines_window_innercv_W32/from_linux_computer/baselines_window_innercv_W32 \
        --iterations 10000 --out runs/winmil/final_W32_concat_BRAU/maxT_table3.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.mil.evaluate import _midrank

NAMES = {"mean_pool": "Mean pooling", "max_pool": "Max pooling", "abmil": "ABMIL", "dsmil": "DSMIL",
         "clam_sb": "CLAM-SB", "lossattn": "Loss-based attention", "transmil": "TransMIL", "bigru": "BiGRU",
         "bilstm": "BiLSTM", "tcn1d": "Temporal 1D-CNN"}


def specimen_probs(pred):
    a = pred.groupby(["seed", "pid", "aspect"], as_index=False).agg(y=("label_specimen", "first"), p=("prob", "mean"))
    s = a.groupby(["seed", "pid"], as_index=False).agg(y=("y", "first"), p=("p", "mean"))
    return s.groupby("pid").agg(y=("y", "first"), p=("p", "mean"))


def delong(y, P):
    """AUCs and DeLong covariance of the rows of P (models x specimens)."""
    o = np.argsort(-y, kind="stable"); y = y[o]; P = P[:, o]
    m = int(y.sum()); n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in P]); ty = np.array([_midrank(r[m:]) for r in P])
    tz = np.array([_midrank(r) for r in P])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    S = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    return auc, S


def diff_stats(y, P):
    """d_j = AUC_0 - AUC_j and its DeLong SE for j = 1..J (row 0 = reference)."""
    auc, S = delong(y, P)
    d = auc[0] - auc[1:]
    var = S[0, 0] + np.diag(S)[1:] - 2 * S[0, 1:]
    return d, np.sqrt(np.maximum(var, 1e-12))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--baselines", required=True, help="folder with <model>__GPcat/predictions.csv")
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--mvn-draws", type=int, default=1_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    fin = specimen_probs(pd.concat([pd.read_csv(f) for f in sorted(resolve_path(a.final).glob("seed_*/predictions.csv"))]))
    models, rows = ["WinMIL-OCT"], [fin.p]
    for key, name in NAMES.items():
        sp = specimen_probs(pd.read_csv(resolve_path(a.baselines) / f"{key}__GPcat" / "predictions.csv"))
        assert (sp.y.reindex(fin.index) == fin.y).all(), key
        models.append(name); rows.append(sp.p.reindex(fin.index))
    y = fin.y.values.astype(int)
    P = np.vstack([r.values for r in rows]).astype(float)

    d, se = diff_stats(y, P)
    T = d / se
    p_raw = 2 * norm.sf(np.abs(T))
    J = len(d)

    rng = np.random.default_rng(a.seed)
    Tb = np.empty((a.iterations, J))
    for b in range(a.iterations):
        while True:
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                break
        db, seb = diff_stats(y[i], P[:, i])
        Tb[b] = (db - d) / seb
    A = np.abs(Tb)

    order = np.argsort(-np.abs(T))                          # strongest first
    p_sd = np.empty(J); run = 0.0
    for r, j in enumerate(order):
        rest = order[r:]
        pj = (np.sum(A[:, rest].max(1) >= abs(T[j])) + 1) / (a.iterations + 1)
        run = max(run, pj); p_sd[j] = run
    p_ss = np.array([(np.sum(A.max(1) >= abs(T[j])) + 1) / (a.iterations + 1) for j in range(J)])

    p_boot_marg = np.array([(np.sum(A[:, j] >= abs(T[j])) + 1) / (a.iterations + 1) for j in range(J)])

    # parametric max-T (Hothorn, Bretz & Westfall 2008): Z ~ N(0, R), R = correlation of the DeLong differences
    auc_o, S = delong(y, P)
    C = S[0, 0] - S[0, 1:][:, None] - S[0, 1:][None, :] + S[1:, 1:]
    R = C / np.outer(se, se)
    Z = np.abs(np.random.default_rng(a.seed + 1).multivariate_normal(np.zeros(J), R, size=a.mvn_draws))
    p_mvn = np.empty(J); run = 0.0
    for r, j in enumerate(order):
        pj = float(np.mean(Z[:, order[r:]].max(1) >= abs(T[j])))
        run = max(run, pj); p_mvn[j] = run

    auc = [roc_auc_score(y, r) for r in P]
    corr = np.corrcoef(Tb.T)
    tab = pd.DataFrame({"baseline": models[1:], "AUC": np.round(auc[1:], 3), "dAUC": np.round(d, 3),
                        "z": np.round(T, 2), "p_DeLong": np.round(p_raw, 4), "p_Holm": np.round(holm(p_raw), 4),
                        "p_maxT_DeLongMVN_stepdown": np.round(p_mvn, 4),
                        "p_boot_marginal": np.round(p_boot_marg, 4),
                        "p_maxT_boot_stepdown": np.round(p_sd, 4), "p_maxT_boot_singlestep": np.round(p_ss, 4)})
    offR = R[~np.eye(J, dtype=bool)]
    print(f"DeLong correlation between comparisons: median {np.median(offR):.2f} ({offR.min():.2f} to {offR.max():.2f})")
    tab = tab.iloc[order].reset_index(drop=True)
    print(f"WinMIL-OCT AUC {auc[0]:.3f}; {a.iterations} specimen-bootstrap resamples")
    print(tab.to_string(index=False))
    off = corr[~np.eye(J, dtype=bool)]
    print(f"correlation of bootstrap statistics between comparisons: median {np.median(off):.2f} "
          f"(range {off.min():.2f} to {off.max():.2f})")
    if a.out:
        out = resolve_path(a.out); tab.to_csv(out, index=False); print(f"-> {out}")


if __name__ == "__main__":
    main()
