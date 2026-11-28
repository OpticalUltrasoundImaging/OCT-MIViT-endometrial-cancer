"""
Nested model selection: choose a configuration (e.g. the window size) inside every outer fold, using only the
inner-CV AUC of the training specimens, and evaluate the chosen configuration on the held-out specimen.

Every candidate run must have been produced by 30_run_winmil.py with the same seeds (it writes
seed_<k>/inner_cv.csv next to predictions.csv).  For each seed and held-out specimen:
    selected = argmax over candidates of inner_auc_specimen   (ties: inner_auc_aspect, then the order of --runs)
The held-out prediction of the selected candidate is kept, so the held-out specimen never influences the choice.

    python scripts/33_nested_selection.py --runs runs/winmil/W{8,16,32,64,128,256,512}_BRAU --name nested_window
    python scripts/33_nested_selection.py --runs runs/winmil/W*_BRAU runs/winmil/W*_clin7 --name nested_window_clinical

Writes runs/winmil/<name>/: seed_<k>/predictions.csv (selected predictions, same format as a normal run,
so 31_evaluate.py works on it), selections.csv (chosen candidate per seed x fold), selection_counts.csv, summary.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.mil.evaluate import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="candidate run folders (order = tie-break preference)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=None, help="default: parent folder of the first run")
    ap.add_argument("--criterion", default="inner_auc_specimen", choices=["inner_auc_specimen", "inner_auc_aspect"])
    a = ap.parse_args()
    runs = [resolve_path(r) for r in a.runs]
    out = (resolve_path(a.out_root) if a.out_root else runs[0].parent) / a.name
    out.mkdir(parents=True, exist_ok=True)

    inner, pred = [], []
    for k, r in enumerate(runs):
        for sd in sorted(r.glob("seed_*")):
            if not (sd / "inner_cv.csv").exists():
                raise FileNotFoundError(f"{sd}/inner_cv.csv missing - rerun 30_run_winmil.py for {r.name}")
            inner.append(pd.read_csv(sd / "inner_cv.csv").assign(candidate=r.name, order=k))
            pred.append(pd.read_csv(sd / "predictions.csv").assign(candidate=r.name))
    inner, pred = pd.concat(inner), pd.concat(pred)
    n_seeds = inner.groupby("candidate").seed.nunique()
    if n_seeds.nunique() != 1:
        raise ValueError(f"candidates have different seeds: {n_seeds.to_dict()}")

    second = "inner_auc_aspect" if a.criterion == "inner_auc_specimen" else "inner_auc_specimen"
    sel = (inner.sort_values([a.criterion, second, "order"], ascending=[False, False, True])
                .groupby(["seed", "pid"], as_index=False).first())
    sel.to_csv(out / "selections.csv", index=False)
    chosen = pred.merge(sel[["seed", "pid", "candidate"]], on=["seed", "pid", "candidate"])
    for s, g in chosen.groupby("seed"):
        (out / f"seed_{s}").mkdir(exist_ok=True)
        g.to_csv(out / f"seed_{s}" / "predictions.csv", index=False)

    counts = (sel.groupby("candidate").size().reindex([r.name for r in runs]).fillna(0).astype(int)
                 .rename("n_selected").to_frame())
    counts["fraction"] = counts.n_selected / len(sel)
    counts.to_csv(out / "selection_counts.csv")
    s = summarize(chosen)
    (out / "summary.json").write_text(json.dumps({"candidates": [r.name for r in runs], "criterion": a.criterion,
                                                  "selection_counts": counts.n_selected.to_dict(), **s}, indent=1))
    print(counts.to_string())
    print(f"[nested] {a.name}: AUC {s['auc']:.3f} ({s['auc_ci95'][0]:.3f}-{s['auc_ci95'][1]:.3f}), per seed "
          f"{s['auc_per_seed_mean']:.3f} +- {s['auc_per_seed_sd']:.3f}, sens {s['sensitivity']:.3f}, spec {s['specificity']:.3f}"
          f"  -> {out}")


if __name__ == "__main__":
    main()
