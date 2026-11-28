"""
Comparison - established MIL and sequence aggregators on EXACTLY the inputs of the WinMIL model.

Same as the final model: the specimens, leave-one-specimen-out folds, windows (from configs/mil/final.yaml: early fusion
of the two encoders, window / stride), clinical variables, 5 seeds averaged, and every choice made on the training
specimens of each fold only.  Baselines (winmil/mil/baselines.py): mean / max pooling, ABMIL, DSMIL, CLAM-SB, TransMIL,
loss-based attention MIL, BiGRU, BiLSTM, temporal 1D-CNN, each with a PCA-initialised projector (D -> 512, 10x lower
LR), late clinical fusion (4 -> 64 -> 32 MLP) and a 2-layer head; class-weighted positive-label-smoothed CE (0.10)
+ auxiliary loss, AdamW (wd 1e-6), batch 16 bags, cosine schedule over 50 epochs, gradient clipping 5.

Protocols
  innercv (default): per outer fold, a 4-fold stratified specimen-grouped inner CV of the training specimens scores
      LR {1e-4, 3e-4} x dropout {0.10, 0.25} x stopping epoch {10, 15, 20, 25, 30, 40, 50} by pooled inner
      out-of-fold specimen AUC; the best pair is refitted on all training specimens (17 trainings per fold)
  fixed: LR 1e-4, dropout 0.25, 50 epochs, last epoch

    python scripts/40_baselines.py --models all                                  # GPU recommended; resumable
    python scripts/40_baselines.py --models transmil bilstm bigru tcn1d mean_pool     # split over two processes
    python scripts/40_baselines.py --models max_pool abmil dsmil clam_sb lossattn
    python scripts/40_baselines.py --table-only --ours runs/winmil/final_W32_concat_BRAU

Outputs runs/baselines/<config name>_<protocol>/<model>/predictions.csv and _table/baseline_table.{csv,md}
"""
import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

import _path  # noqa: F401
from winmil.config import load_config, resolve_path
from winmil.mil import baselines as bm
from winmil.mil.evaluate import load_run
from winmil.mil.metadata import Metadata
from winmil.mil.windows import build_aspects, load_embeddings

# protocol C grid (as in the R1.3(3) baselines): base LR x dropout
GRID = [{"lr": 1e-4, "dropout": 0.10}, {"lr": 1e-4, "dropout": 0.25}, {"lr": 3e-4, "dropout": 0.10}, {"lr": 3e-4, "dropout": 0.25}]
TYPES = {"mean_pool": "Pooling", "max_pool": "Pooling", "abmil": "Attention MIL", "dsmil": "Attention MIL",
         "clam_sb": "Attention MIL", "lossattn": "Attention MIL", "transmil": "Transformer MIL",
         "bigru": "Sequence (pull-back order)", "bilstm": "Sequence (pull-back order)",
         "tcn1d": "Sequence (pull-back order)"}


# ----------------------------------------------------------------------------- data
def build_windows(cfg):
    dc, wc = cfg["data"], cfg["windows"]
    W = int(wc["window"]); S = int(wc.get("stride") or max(1, W // 2))
    X, man = load_embeddings(dc["embedding_sets"], dc.get("bags_root", "bags"))
    asp = build_aspects(X, man, W, S)
    return ([(x.pid, x.aspect) for x in asp], [x.windows.astype(np.float32) for x in asp],
            np.array([x.label_aspect for x in asp]), np.array([x.label_specimen for x in asp]))


def positive_smoothed_ce(logits, target, class_weights, smoothing):
    soft = torch.stack([1.0 - target.float(), target.float()], 1)
    soft = torch.where(target.view(-1, 1) == 1, torch.tensor([smoothing, 1 - smoothing], device=logits.device), soft)
    per = -(soft * F.log_softmax(logits, 1)).sum(1)
    return (per * class_weights[target]).mean()


# ----------------------------------------------------------------------------- training
class Bags:
    """All aspects of one encoder as one padded tensor (instances in pull-back order)."""

    def __init__(self, wins, keys, ya, ys, device):
        self.wins, self.keys, self.ya, self.ys = wins, keys, ya, ys
        self.pids = np.array([k[0] for k in keys])
        self.D = wins[0].shape[1]
        self.n_max = max(len(w) for w in wins)
        X = torch.zeros(len(wins), self.n_max, self.D); m = torch.zeros(len(wins), self.n_max, dtype=torch.bool)
        for i, w in enumerate(wins):
            X[i, :len(w)] = torch.from_numpy(w); m[i, :len(w)] = True
        self.X, self.mask, self.y = X.to(device), m.to(device), torch.tensor(ya, device=device)


def fit_predict(key, B, meta, tr, ev, hp, a, seed, device, eval_epochs):
    """Train on bags `tr` (PCA, metadata scaling and class weights from `tr` only) with hyper-parameters `hp`
    for max(eval_epochs) epochs of a cosine schedule of length a.epochs; return {epoch: P(malignant) of bags `ev`}."""
    torch.manual_seed(seed); np.random.seed(seed % 2 ** 32)
    pca = PCA(n_components=min(a.proj_dim, B.D), random_state=seed % 2 ** 31).fit(np.concatenate([B.wins[i] for i in tr]))
    comps = pca.components_
    if comps.shape[0] < a.proj_dim:
        comps = np.vstack([comps, np.random.default_rng(seed).normal(0, 1e-3, (a.proj_dim - comps.shape[0], B.D))])
    M = None
    if meta is not None:
        meta.fit(np.unique(B.pids[tr]))
        M = torch.tensor(np.stack([meta.get(*k) for k in B.keys]), dtype=torch.float32, device=device)
    model = bm.build_model(key, input_dim=B.D, pca_components=comps.astype(np.float32), pca_mean=pca.mean_.astype(np.float32),
                           metadata_dim=0 if M is None else M.shape[1], use_metadata=M is not None,
                           projection_dim=a.proj_dim, dropout=hp["dropout"], max_instances=B.n_max).to(device)
    proj = list(model.input_projection.parameters())
    base = [p for n, p in model.named_parameters() if not n.startswith("input_projection.")]
    opt = torch.optim.AdamW([{"params": base, "lr": hp["lr"]}, {"params": proj, "lr": hp["lr"] * 0.1}], weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    counts = np.bincount(B.ya[tr], minlength=2)
    cw = torch.tensor([len(tr) / (2.0 * max(1, c)) for c in counts], dtype=torch.float32, device=device)
    wb, wa = model.loss_weights
    g = torch.Generator().manual_seed(seed)
    tr_t, ev_t = torch.tensor(tr), torch.tensor(ev, device=device)
    out = {}
    for epoch in range(1, max(eval_epochs) + 1):
        model.train()
        order = tr_t[torch.randperm(len(tr_t), generator=g)]
        for s in range(0, len(order), a.batch_size):
            idx = order[s:s + a.batch_size].to(device)
            n = int(B.mask[idx].sum(1).max())
            o = model(B.X[idx, :n], B.mask[idx, :n], None if M is None else M[idx], labels=B.y[idx])
            loss = wb * positive_smoothed_ce(o["logits"], B.y[idx], cw, a.smoothing)
            if wa:
                loss = loss + wa * o["auxiliary_loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if epoch in eval_epochs:
            model.eval()
            with torch.no_grad():
                n = int(B.mask[ev_t].sum(1).max())
                out[epoch] = torch.softmax(model(B.X[ev_t, :n], B.mask[ev_t, :n], None if M is None else M[ev_t])["logits"],
                                           1)[:, 1].cpu().numpy()
    return out, bm.count_parameters(model)


def specimen_auc(B, idx, prob):
    d = pd.DataFrame({"pid": B.pids[idx], "y": B.ys[idx], "p": prob}).groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
    return roc_auc_score(d.y, d.p) if d.y.nunique() == 2 else np.nan


def select_innercv(key, B, meta, tr, a, seed, device):
    """Protocol C: choose (grid point, epoch) by inner 4-fold specimen-grouped CV on the training bags only.
    Out-of-fold predictions of the 4 inner folds are pooled and scored by specimen-level AUC."""
    tr_p = np.unique(B.pids[tr])
    lab = np.array([B.ys[np.flatnonzero(B.pids == q)[0]] for q in tr_p])
    cv = StratifiedKFold(a.inner_folds, shuffle=True, random_state=seed % 2 ** 31)
    epochs = a.eval_epochs
    oof = {(g, e): np.zeros(len(tr)) for g in range(len(GRID)) for e in epochs}
    for k, (ip, vp) in enumerate(cv.split(tr_p, lab)):
        itr = tr[np.isin(B.pids[tr], tr_p[ip])]; iva_mask = np.isin(B.pids[tr], tr_p[vp]); iva = tr[iva_mask]
        for gi, hp in enumerate(GRID):
            preds, _ = fit_predict(key, B, meta, itr, iva, hp, a, seed + 101 * k + 7 * gi, device, epochs)
            for e in epochs:
                oof[(gi, e)][iva_mask] = preds[e]
    scores = {ge: specimen_auc(B, tr, v) for ge, v in oof.items()}
    # best inner AUC; ties -> earlier epoch, then the lower-capacity / lower-LR grid point (grid order)
    best = max(scores, key=lambda ge: (np.nan_to_num(scores[ge], nan=-1), -ge[1], -ge[0]))
    return best, scores[best]


def run_model(key, cfg, a, device):
    enc = "fused"
    out = resolve_path(a.out) / key
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.csv"
    done = pd.read_csv(path) if path.exists() else None
    keys, wins, ya, ys = build_windows(cfg)
    B = Bags(wins, keys, ya, ys, device)
    a.proj_dim = a.proj_dim_arg or min(512, B.D)
    cc = cfg.get("clinical", {})
    meta = Metadata(cc["csv"], cc["features"]) if cc.get("use", True) else None
    spec_y = {k[0]: s for k, s in zip(keys, ys)}
    pids = sorted(spec_y)
    t0 = time.time()
    for seed_i in a.seeds:
        for f, pid in enumerate(pids):
            if a.folds and pid not in a.folds:
                continue
            if done is not None and ((done.seed == seed_i) & (done.pid == pid)).any():
                continue
            seed = 1000003 * seed_i + 7919 * f
            tr = np.flatnonzero(B.pids != pid); te = np.flatnonzero(B.pids == pid)
            if a.protocol == "innercv":
                (gi, ep), inner_auc = select_innercv(key, B, meta, tr, a, seed, device)
                hp = GRID[gi]
            else:
                gi, ep, inner_auc, hp = -1, a.epochs, np.nan, {"lr": a.lr, "dropout": a.dropout}
            preds, n_par = fit_predict(key, B, meta, tr, te, hp, a, seed, device, [ep])     # refit on all 56 specimens
            rows = [{"model": key, "encoder": enc, "seed": seed_i, "pid": pid, "aspect": keys[i][1],
                     "label_aspect": int(ya[i]), "label_specimen": int(spec_y[pid]), "prob": float(p),
                     "protocol": a.protocol, "grid_index": gi, "lr": hp["lr"], "dropout": hp["dropout"], "epoch": ep,
                     "inner_auc": inner_auc, "n_parameters": n_par} for i, p in zip(te, preds[ep])]
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"[base] {key}/{enc} seed {seed_i} fold {f + 1}/{len(pids)} specimen {pid}: grid {gi} epoch {ep} "
                  f"inner AUC {inner_auc:.3f}  p={np.mean(preds[ep]):.2f}  ({time.time() - t0:.0f}s)", flush=True)
        print(f"[base] {key}/{enc} seed {seed_i} done ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- table (same metric definitions as R1.3(3))
def metrics(y, p):
    pr = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pr), "balanced_accuracy": balanced_accuracy_score(y, pr),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)}


def boot_ci(y, p, iterations=5000, seed=20261022):
    rng = np.random.default_rng(seed); v = []
    for _ in range(iterations):
        while True:
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                break
        v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    o = np.empty(N); o[J] = T
    return o


def delong(y, p1, p2):
    """Two-sided paired DeLong test."""
    from scipy import stats
    y = np.asarray(y).astype(int); o = np.argsort(-y, kind="stable"); y = y[o]
    P = np.vstack([np.asarray(p1)[o], np.asarray(p2)[o]]); m = int(y.sum()); n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in P]); ty = np.array([_midrank(r[m:]) for r in P]); tz = np.array([_midrank(r) for r in P])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    S = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return float(2 * stats.norm.sf(abs(auc[0] - auc[1]) / np.sqrt(var))) if var > 0 else 1.0


def specimen_by_seed(pred):
    """aspect rows (seed, encoder) -> specimen probability per seed (encoders averaged = late fusion)."""
    a = pred.groupby(["seed", "pid", "aspect"], as_index=False).agg(y=("label_specimen", "first"), p=("prob", "mean"))
    return a.groupby(["seed", "pid"], as_index=False).agg(y=("y", "first"), p=("p", "mean"))


def table(a):
    root = resolve_path(a.out)
    rows, spec_all = [], []
    entries = []
    for key in bm.MODEL_KEYS:
        f = root / key / "predictions.csv"
        if f.exists():
            entries.append((bm.DISPLAY_NAMES[key], TYPES[key], pd.read_csv(f)))
    if a.ours and (resolve_path(a.ours)).exists():
        d = load_run(resolve_path(a.ours)).assign(encoder="winmil")
        entries.append(("WinMIL, linear window classifier (proposed)", "WinMIL", d))
    n_full = max((e[2].pid.nunique() for e in entries), default=0)     # all specimens of the cohort
    for name, typ, pred in entries:
        nseed = pred.groupby("seed").encoder.nunique()
        if len(nseed) < len(a.seeds) or nseed.nunique() > 1 or pred.groupby(["seed", "encoder"]).pid.nunique().min() < n_full:
            print(f"[table] {name}: incomplete, skipped"); continue
        sb = specimen_by_seed(pred)
        per = [roc_auc_score(g.y, g.p) for _, g in sb.groupby("seed")]
        ens = sb.groupby("pid", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
        y, p = ens.y.to_numpy(int), ens.p.to_numpy(float)
        m = metrics(y, p); lo, hi = boot_ci(y, p)
        rows.append({"Method": name, "Type": typ, "AUC": m["auc"], "ci_lo": lo, "ci_hi": hi,
                     "AUC (95% CI)": f"{m['auc']:.3f} ({lo:.3f}-{hi:.3f})",
                     "AUC per seed, mean ± SD": f"{np.mean(per):.3f} ± {np.std(per, ddof=1):.3f}",
                     "Accuracy": round(m["accuracy"], 3), "Balanced accuracy": round(m["balanced_accuracy"], 3),
                     "Sensitivity": round(m["sensitivity"], 3), "Specificity": round(m["specificity"], 3),
                     "n_specimens": len(ens), "n_models": int(pred.groupby(["seed", "encoder"]).ngroups)})
        spec_all.append(ens.assign(method=name))
    if not rows:
        return
    df = pd.DataFrame(rows)
    ours_name = [m for m in df.Method if "proposed" in m]
    if ours_name:
        ref = [e for e in spec_all if e.method.iat[0] == ours_name[0]][0].set_index("pid")
        df["DeLong p vs proposed"] = [np.nan if m == ours_name[0] else round(delong(
            ref.y.values, ref.p.values, e.set_index("pid").loc[ref.index, "p"].values), 3)
            for m, e in zip(df.Method, spec_all)]
    out = root / "_table"; out.mkdir(exist_ok=True)
    df.to_csv(out / "baseline_table.csv", index=False)
    pd.concat(spec_all).to_csv(out / "specimen_predictions.csv", index=False)
    cols = ["Method", "Type", "AUC (95% CI)", "AUC per seed, mean ± SD", "Accuracy", "Balanced accuracy", "Sensitivity",
            "Specificity"] + (["DeLong p vs proposed"] if "DeLong p vs proposed" in df else [])
    md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows())
    (out / "baseline_table.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mil/final.yaml", help="inputs (embeddings, windows, clinical) to match")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. windows.window=128")
    ap.add_argument("--ours", default=None, help="run folder of the proposed model (default runs/winmil/<name>)")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--proj-dim", type=int, default=None, help="projector width (default min(512, D))")
    ap.add_argument("--lr", type=float, default=1e-4, help="fixed protocol only")
    ap.add_argument("--dropout", type=float, default=0.25, help="fixed protocol only")
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=50, help="cosine schedule length (and fixed-protocol epochs)")
    ap.add_argument("--protocol", choices=["innercv", "fixed"], default="innercv")
    ap.add_argument("--inner-folds", type=int, default=4)
    ap.add_argument("--eval-epochs", type=int, nargs="+", default=[10, 15, 20, 25, 30, 40, 50])
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="subset of specimen IDs (testing only)")
    ap.add_argument("--smoothing", type=float, default=0.10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="default runs/baselines/<config name>_<protocol>")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config(a.config, a.set)
    a.out = a.out or f"runs/baselines/{cfg['name']}_{a.protocol}"
    a.ours = a.ours or str(resolve_path(cfg["output_root"]) / cfg["name"])
    a.proj_dim_arg = a.proj_dim
    a.eval_epochs = sorted(e for e in a.eval_epochs if e <= a.epochs)
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if not a.table_only:
        for key in (bm.MODEL_KEYS if a.models == ["all"] else a.models):
            run_model(key, cfg, a, device)
    table(a)

if __name__ == "__main__":
    main()
