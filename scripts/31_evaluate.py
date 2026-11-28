"""
Step 4 - specimen-level results of one or more runs (ensemble = mean probability over seeds).

    python scripts/31_evaluate.py --run runs/winmil/final_W32_concat_BRAU
    python scripts/31_evaluate.py --run runs/winmil/final_W32_concat_BRAU runs/winmil/W128 --ref final_W32_concat_BRAU

Writes <first run>/summary/: summary.json, results_table.{csv,md}, specimen_predictions.csv, roc.{png,pdf}
Metrics: AUC with 95% specimen-bootstrap CI (5,000 resamples), AUC per seed (mean +- SD), and accuracy, balanced
accuracy, sensitivity, specificity, PPV, NPV at the fixed threshold 0.5 on the calibrated probability; Brier score;
paired DeLong p-value against --ref when several runs are given.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from winmil.config import resolve_path
from winmil.mil.evaluate import delong_p, ensemble, load_run, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="run name used as DeLong reference (default: the first)")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    runs = [resolve_path(r) for r in a.run]
    preds = {r.name: load_run(r) for r in runs}
    ref = a.ref or runs[0].name
    rows, ens = [], {}
    for name, pred in preds.items():
        s = summarize(pred, a.bootstrap)
        ens[name] = ensemble(pred)
        rows.append({"Run": name, "Seeds": len(s["seeds"]),
                     "AUC (95% CI)": f"{s['auc']:.3f} ({s['auc_ci95'][0]:.3f}-{s['auc_ci95'][1]:.3f})",
                     "AUC per seed": f"{s['auc_per_seed_mean']:.3f} ± {s['auc_per_seed_sd']:.3f}",
                     "Accuracy": round(s["accuracy"], 3), "Balanced accuracy": round(s["balanced_accuracy"], 3),
                     "Sensitivity": round(s["sensitivity"], 3), "Specificity": round(s["specificity"], 3),
                     "PPV": round(s["ppv"], 3), "NPV": round(s["npv"], 3), "Brier": round(s["brier"], 3),
                     "_summary": s})
    if len(preds) > 1:
        r0 = ens[ref]
        for r in rows:
            e = ens[r["Run"]].loc[r0.index]
            r["DeLong p vs " + ref] = "" if r["Run"] == ref else round(delong_p(r0.y.values, r0.p.values, e.p.values), 3)

    out = runs[0] / "summary"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps({r["Run"]: r["_summary"] for r in rows}, indent=1))
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_summary"} for r in rows])
    df.to_csv(out / "results_table.csv", index=False)
    md = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + \
         "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
    (out / "results_table.md").write_text(md, encoding="utf-8")
    pd.concat([e.assign(run=n) for n, e in ens.items()]).rename(columns={"y": "label", "p": "prob"}) \
        .to_csv(out / "specimen_predictions.csv")
    print(md)

    if not a.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        for (name, e), r in zip(ens.items(), rows):
            f, t, _ = roc_curve(e.y, e.p)
            ax.plot(f, t, lw=1.4, label=f"{name}: AUC {r['AUC (95% CI)']}")
        ax.plot([0, 1], [0, 1], color="0.8", lw=0.6)
        ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.set_aspect("equal")
        ax.legend(fontsize=5.5, frameon=False, loc="lower right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"roc.{ext}", dpi=600)
    print(f"[evaluate] -> {out}")


if __name__ == "__main__":
    main()
