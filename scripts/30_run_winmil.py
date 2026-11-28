"""
Step 3 - train and evaluate the WinMIL model by leave-one-specimen-out cross-validation.

    python scripts/30_run_winmil.py --config configs/mil/final.yaml
    python scripts/30_run_winmil.py --config configs/mil/final.yaml --seeds 0          # one seed
    python scripts/30_run_winmil.py --config configs/mil/final.yaml --set protocol.n_jobs=8
    python scripts/30_run_winmil.py --config configs/mil/final.yaml --set windows.window=64 windows.stride=32 name=W64

Writes runs/winmil/<name>/seed_<k>/
    predictions.csv     one row per held-out aspect: seed, pid, aspect, labels, prob (calibrated P(malignant))
    window_scores.csv   score of every window of every held-out aspect (localisation profile)
    inner_cv.csv        per outer fold: inner-CV AUC on the training specimens only (for 33_nested_selection.py)
and runs/winmil/<name>/config.yaml.  A seed whose predictions.csv exists is skipped.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

import _path  # noqa: F401
from winmil.config import dump_config, load_config, resolve_path
from winmil.mil.metadata import Metadata
from winmil.mil.model import WinMIL
from winmil.mil.windows import build_aspects, load_embeddings


def run_fold(pid, aspects, meta, mcfg, ccfg, seed):
    warnings.filterwarnings("ignore")
    pids = np.array([a.pid for a in aspects])
    te, tr = np.flatnonzero(pids == pid), np.flatnonzero(pids != pid)
    M = None
    if meta is not None:
        meta.fit(np.unique(pids[tr]))                                  # scaling from the training specimens only
        M = np.stack([meta.get(a.pid, a.aspect) for a in aspects]) * float(ccfg.get("weight", 3.0))
    model = WinMIL(aspects, M, mcfg["c_grid"], mcfg.get("aggregation", "top25"), int(mcfg.get("inner_folds", 4)))
    out = model.predict_fold(tr, te, seed)
    rows, wrows = [], []
    for i, p, prof in zip(te, out["prob"], out["window_scores"]):
        a = aspects[i]
        rows.append({"seed": seed, "pid": a.pid, "aspect": a.aspect, "label_aspect": a.label_aspect,
                     "label_specimen": a.label_specimen, "prob": float(p), "n_windows": len(a.windows)})
        wrows += [{"seed": seed, "pid": a.pid, "aspect": a.aspect, "label_aspect": a.label_aspect,
                   "frame_start": f0, "frame_end": f1, "score": float(s)} for (f0, f1), s in zip(a.spans, prof)]
    irow = {"seed": seed, "pid": pid, **out["inner"]}
    return rows, wrows, irow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mil/final.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. windows.window=64 name=W64")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    dc, wc, cc, mc, pc = cfg["data"], cfg["windows"], cfg.get("clinical", {}), cfg["model"], cfg["protocol"]
    out = resolve_path(cfg["output_root"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")

    t0 = time.time()
    W = int(wc["window"]); S = int(wc.get("stride") or max(1, W // 2))
    X, man = load_embeddings(dc["embedding_sets"], dc.get("bags_root", "bags"))
    aspects = build_aspects(X, man, W, S)
    del X
    meta = (Metadata(cc["csv"], cc["features"], exclude=cc.get("exclude"), scaling=cc.get("scaling", "zscore"),
                     binary=cc.get("binary", "keep"), on_missing=cc.get("on_missing", "impute"))
            if cc.get("use", True) else None)
    pids = sorted({x.pid for x in aspects})
    n_win = [len(x.windows) for x in aspects]
    print(f"[winmil] {cfg['name']}: {len(pids)} specimens, {len(aspects)} aspects, D={aspects[0].windows.shape[1]}, "
          f"window {W} / stride {S} -> {np.median(n_win):.0f} windows per aspect (range {min(n_win)}-{max(n_win)}), "
          f"clinical={'none' if meta is None else meta.cols}  ({time.time() - t0:.0f}s)", flush=True)

    for seed in (a.seeds if a.seeds is not None else pc["seeds"]):
        sd = out / f"seed_{seed}"
        if (sd / "predictions.csv").exists():
            print(f"[winmil] seed {seed}: done already, skipped"); continue
        sd.mkdir(exist_ok=True)
        ts = time.time()
        n_jobs = int(pc.get("n_jobs", 1))
        if n_jobs > 1:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=n_jobs)(delayed(run_fold)(p, aspects, meta, mc, cc, seed) for p in pids)
        else:
            res = [run_fold(p, aspects, meta, mc, cc, seed) for p in pids]
        pred = pd.DataFrame([r for rows, _, _ in res for r in rows])
        pd.DataFrame([r for _, w, _ in res for r in w]).to_csv(sd / "window_scores.csv", index=False)
        pd.DataFrame([i for _, _, i in res]).to_csv(sd / "inner_cv.csv", index=False)   # for nested selection
        pred.to_csv(sd / "predictions.csv", index=False)
        from sklearn.metrics import roc_auc_score
        sp = pred.groupby("pid").agg(y=("label_specimen", "first"), p=("prob", "mean"))
        print(f"[winmil] seed {seed}: specimen AUC {roc_auc_score(sp.y, sp.p):.3f}  ({time.time() - ts:.0f}s)", flush=True)
    print(f"[winmil] done -> {out}   (summary: python scripts/31_evaluate.py --run {out})")


if __name__ == "__main__":
    main()
