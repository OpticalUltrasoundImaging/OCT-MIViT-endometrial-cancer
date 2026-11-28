"""
Step 5 - lesion-localisation figure: B-scans along the pull-back (top) and the window malignancy score (bottom).

For each selected aspect: B-scans sampled along the pull-back (the most suspicious window always included, red frame)
and the window score along the pull-back = sigmoid of the window classifier output, averaged over the seeds of the run
(band = +-1 SD).  Shaded = the top-25% windows that form the aspect score.

    python scripts/32_plot_localization.py --run runs/winmil/final_W32_concat_BRAU
    python scripts/32_plot_localization.py --run runs/winmil/final_W32_concat_BRAU --cases 69:posterior 55:anterior
    python scripts/32_plot_localization.py --run runs/winmil/final_W32_concat_BRAU --all     # one figure per aspect

Images are read from data/DS_singleChannel (or data/DS_threeChannels with --image prgb) via data/manifest.csv.
Outputs <run>/figures/localization/: localization_figure.{png,pdf,svg}, all/<pid>_<aspect>.png, window_scores_ensemble.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from winmil.config import resolve_path

DEFAULT_CASES = ["69:posterior", "55:anterior", "22:posterior", "60:posterior"]


def load_scores(run):
    seeds = sorted(d for d in resolve_path(run).glob("seed_*") if (d / "window_scores.csv").exists())
    if not seeds:
        raise FileNotFoundError(f"no seed_*/window_scores.csv under {run}")
    W = pd.concat([pd.read_csv(d / "window_scores.csv").assign(run=d.name) for d in seeds])
    W["prob"] = 1.0 / (1.0 + np.exp(-W["score"].clip(-30, 30)))
    win = (W.groupby(["pid", "aspect", "label_aspect", "frame_start", "frame_end"], as_index=False)
             .agg(prob=("prob", "mean"), prob_sd=("prob", "std"), n_runs=("run", "nunique")))
    P = pd.concat([pd.read_csv(d / "predictions.csv") for d in seeds])
    asp = P.groupby(["pid", "aspect"]).agg(p_aspect=("prob", "mean"), label_specimen=("label_specimen", "first"))
    return win, asp, [d.name for d in seeds]


def pick_frames(g, frames_all, n):
    """n B-scans evenly along the pull-back; the centre of the highest-scoring window replaces the nearest one."""
    lo, hi = frames_all.min(), frames_all.max()
    targets = list(np.linspace(lo + 0.04 * (hi - lo), hi - 0.04 * (hi - lo), n))
    pk = g.loc[g["prob"].idxmax()]
    peak = 0.5 * (pk["frame_start"] + pk["frame_end"])
    k = int(np.argmin([abs(t - peak) for t in targets]))
    targets[k] = peak
    chosen = [int(frames_all[np.argmin(np.abs(frames_all - t))]) for t in targets]
    return chosen, k


def read_img(path, mode):
    from PIL import Image
    im = Image.open(path)
    return np.asarray(im.convert("L" if mode == "gray" else "RGB"))


def build_enface(m, root, rows):
    """En face image of one aspect: mean intensity of depth rows rows[0]:rows[1] of every grayscale B-scan.
    Columns are placed at their frame index (gaps in the pull-back stay empty); returns (lateral x frames), frame0."""
    f0, f1 = int(m["frame"].min()), int(m["frame"].max())
    E = np.full((256, f1 - f0 + 1), np.nan, np.float32)
    for fr, rel in zip(m["frame"].values, m["rel_path"].values):
        try:
            b = read_img(root / rel.replace("\\", "/"), "gray").astype(np.float32)
            col = b[rows[0]:rows[1], :].mean(0)
            if col.shape[0] != E.shape[0]:
                col = np.interp(np.linspace(0, len(col) - 1, E.shape[0]), np.arange(len(col)), col)
            E[:, int(fr) - f0] = col
        except Exception:
            pass
    lo, hi = np.nanpercentile(E, [1, 99.5])
    return np.clip((E - lo) / max(hi - lo, 1e-6), 0, 1), f0


def draw_case(fig, gs_top, gs_bot, case, win, asp, man, a, label=None, gs_enf=None, below=False):
    """below=True: B-scan row under the score profile (layout en face / score / B-scans)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    pid, aspect = case[0], case[1]
    rng = case[2] if len(case) > 2 else None           # optional (first, last) frame: show only this stretch
    g = win[(win.pid == pid) & (win.aspect == aspect)].sort_values("frame_start")
    q_all = np.sort(g["prob"].values)[::-1]                # top 25% of the WHOLE aspect (what the model pools)
    thr = q_all[max(1, int(np.ceil(0.25 * len(q_all)))) - 1]
    if rng is not None:
        g = g[(g.frame_start >= rng[0]) & (g.frame_end <= rng[1])]
    if g.empty:
        raise KeyError(f"no window scores for specimen {pid} {aspect}")
    m = man[(man.pid == pid) & (man.aspect == aspect)].sort_values("frame")
    if rng is not None:
        m = m[(m.frame >= rng[0]) & (m.frame <= rng[1])]
    frames_all = m["frame"].values
    chosen, k_peak = pick_frames(g, frames_all, a.n_bscans)
    root = resolve_path("data/DS_singleChannel" if a.image == "gray" else "data/DS_threeChannels")

    centers = 0.5 * (g["frame_start"].values + g["frame_end"].values)
    p = g["prob"].values
    lab = int(g["label_aspect"].iat[0])
    pa = float(asp.loc[(pid, aspect), "p_aspect"])

    ax = fig.add_subplot(gs_bot)
    col = "#c0392b" if lab == 1 else "#2c6fbb"
    top = p >= thr                                                         # top-25% windows that form the score
    ax.fill_between(centers, 0, p, where=top, interpolate=False, color=col, alpha=0.16, lw=0, step=None)
    ax.plot(centers[top], np.full(top.sum(), 0.015), "|", color=col, ms=4, mew=1.0)
    if "prob_sd" in g and g["prob_sd"].notna().any():
        sd = g["prob_sd"].fillna(0).values
        ax.fill_between(centers, np.clip(p - sd, 0, 1), np.clip(p + sd, 0, 1), color=col, alpha=0.18, lw=0)
    ax.plot(centers, p, color=col, lw=1.4)
    ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlim(frames_all.min(), frames_all.max())
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("window\nscore", fontsize=7)
    ax.set_xlabel("B-scan index along the pull-back", fontsize=7)
    ax.tick_params(labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    axes_img = [fig.add_subplot(gs_top[0, j]) for j in range(a.n_bscans)]
    for j, (axi, fr) in enumerate(zip(axes_img, chosen)):
        rel = m.loc[m.frame == fr, "rel_path"].iat[0].replace("\\", "/")
        try:
            img = read_img(root / rel, a.image)
            axi.imshow(img, cmap="gray" if img.ndim == 2 else None, aspect="auto", interpolation="lanczos")
        except Exception as e:  # missing image -> keep the layout
            axi.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=6)
            print(f"[warn] {root / rel}: {e}")
        axi.set_xticks([]); axi.set_yticks([])
        sc = float(np.interp(fr, centers, p))
        edge = "#c0392b" if j == k_peak else "0.6"
        for s in axi.spines.values():
            s.set_edgecolor(edge); s.set_linewidth(1.6 if j == k_peak else 0.5)
        tkw = dict(fontsize=5.5, color="#c0392b" if j == k_peak else "0.25",
                   fontweight="bold" if j == k_peak else "normal")
        if below:                                                           # caption under the B-scan
            axi.set_xlabel(f"#{fr}  ({sc:.2f})", labelpad=1.5, **tkw)
        else:
            axi.set_title(f"#{fr}  ({sc:.2f})", pad=1.5, **tkw)
        con = ConnectionPatch(xyA=(0.5, 1.0 if below else 0.0), coordsA=axi.transAxes,
                              xyB=(fr, 0.0) if below else (fr, sc), coordsB=ax.transData,
                              color="#c0392b" if j == k_peak else "0.55", lw=0.6 if j != k_peak else 0.9,
                              ls="-" if j == k_peak else "--")
        fig.add_artist(con)
        ax.plot([fr], [sc], "o", ms=2.5, color="#c0392b" if j == k_peak else "0.3", zorder=5)
        if below:
            ax.plot([fr, fr], [0, 1.02], color="#c0392b" if j == k_peak else "0.6", lw=0.5,
                    ls="-" if j == k_peak else "--", zorder=1)

    if gs_enf is not None:                                                  # en face row, aligned with the profile
        axe = fig.add_subplot(gs_enf)
        groot = resolve_path("data/DS_singleChannel")
        E, f0 = build_enface(m, groot, a.enface_rows)
        axe.imshow(np.ma.masked_invalid(E), cmap="gray", aspect="auto", interpolation="nearest",
                   extent=(f0 - 0.5, f0 + E.shape[1] - 0.5, E.shape[0], 0))
        axe.set_facecolor("white")
        axe.set_xlim(frames_all.min(), frames_all.max())
        axe.set_xticks([]); axe.set_yticks([])
        axe.set_ylabel("en face", fontsize=6.5)
        for s in axe.spines.values():
            s.set_linewidth(0.5); s.set_edgecolor("0.5")
        for j, (axi, fr) in enumerate(zip(axes_img, chosen)):
            pk = j == k_peak
            axe.axvline(fr, color="#c0392b" if pk else "#f1c40f", lw=0.9 if pk else 0.6, ls="-" if pk else "--")
            xyb, cb = ((fr, 1.02), ax.transData) if below else ((0.5, 1.0), axi.transAxes)
            con = ConnectionPatch(xyA=(fr, E.shape[0]), coordsA=axe.transData, xyB=xyb, coordsB=cb,
                                  color="#c0392b" if pk else "0.55", lw=0.6, ls="-" if pk else "--")
            fig.add_artist(con)
        axes_img[0] = axe   # header goes above the en face row

    truth = "malignant" if lab == 1 else "benign"
    head = f"{label + '  ' if label else ''}Specimen {pid}, {aspect}  |  ground truth: {truth}  |  " \
           f"predicted P(malignant) = {pa:.2f}"
    axes_img[0].annotate(head, xy=(0, 1), xycoords="axes fraction", xytext=(0, 11), textcoords="offset points",
                         fontsize=7.5, fontweight="bold", ha="left", va="bottom")


def make_figure(cases, win, asp, man, a, out_base, labels=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
    n = len(cases)
    fig = plt.figure(figsize=(a.width, a.panel_height * n))
    esb = a.enface and a.layout == "enface-score-bscan"
    outer = GridSpec(n, 1, figure=fig, hspace=0.42 if esb else 0.62, left=0.075, right=0.985, top=1 - 0.30 / (a.panel_height * n),
                     bottom=0.42 / (a.panel_height * n))
    for i, c in enumerate(cases):
        if a.enface and a.layout == "enface-score-bscan":
            inner = GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[i], height_ratios=[0.8, 1.15, 0.42, 1.0],
                                            hspace=0.3)                    # row 2 = room for the x-axis label
            bs = GridSpecFromSubplotSpec(1, a.n_bscans, subplot_spec=inner[3], wspace=0.06)
            draw_case(fig, bs, inner[1], c, win, asp, man, a, label=f"({chr(97 + i)})" if labels else None,
                      gs_enf=inner[0], below=True)
        elif a.enface:
            inner = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[i], height_ratios=[0.8, 1.0, 1.15], hspace=0.5)
            top = GridSpecFromSubplotSpec(1, a.n_bscans, subplot_spec=inner[1], wspace=0.06)
            draw_case(fig, top, inner[2], c, win, asp, man, a, label=f"({chr(97 + i)})" if labels else None,
                      gs_enf=inner[0])
        else:
            inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i], height_ratios=[1.0, 1.15], hspace=0.55)
            top = GridSpecFromSubplotSpec(1, a.n_bscans, subplot_spec=inner[0], wspace=0.06)
            draw_case(fig, top, inner[1], c, win, asp, man, a, label=f"({chr(97 + i)})" if labels else None)
    for ext in a.formats:
        fig.savefig(f"{out_base}.{ext}", dpi=a.dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with seed_*/window_scores.csv")
    ap.add_argument("--cases", nargs="*", default=DEFAULT_CASES, help="pid:aspect, e.g. 69:posterior")
    ap.add_argument("--all", action="store_true", help="also write one figure per aspect")
    ap.add_argument("--n-bscans", type=int, default=8)
    ap.add_argument("--image", choices=["gray", "prgb"], default="gray")
    ap.add_argument("--width", type=float, default=7.16, help="inches (IEEE double column = 7.16)")
    ap.add_argument("--panel-height", type=float, default=2.05, help="inches per aspect")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--enface", action="store_true", help="add an en face row (depth slice of the volume) above the B-scans")
    ap.add_argument("--enface-rows", type=int, nargs=2, default=[50, 65], help="depth rows averaged for the en face image")
    ap.add_argument("--layout", choices=["bscan-score", "enface-score-bscan"], default="bscan-score",
                    help="with --enface: en face / B-scans / score (default) or en face / score / B-scans")
    ap.add_argument("--all-dpi", type=int, default=200, help="dpi of the per-aspect figures written with --all")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf", "svg"])
    ap.add_argument("--out", default=None, help="default <run>/figures/localization")
    a = ap.parse_args()

    out = resolve_path(a.out) if a.out else resolve_path(a.run) / "figures" / "localization"
    out.mkdir(parents=True, exist_ok=True)
    win, asp, runs = load_scores(a.run)
    print(f"[loc] averaged {len(runs)} seeds: {runs}")
    win.to_csv(out / "window_scores_ensemble.csv", index=False)
    man = pd.read_csv(resolve_path("data/manifest.csv"), usecols=["pid", "aspect", "frame", "rel_path"])

    def parse(c):
        f = c.split(":")
        out = (int(f[0]), f[1])
        if len(f) > 2:                                   # pid:aspect:first-last
            lo, hi = f[2].split("-")
            out = out + ((int(lo), int(hi)),)
        return out
    cases = [parse(c) for c in a.cases]
    make_figure(cases, win, asp, man, a, out / "localization_figure")
    print(f"[loc] {out / 'localization_figure'}.{{{','.join(a.formats)}}}")
    if a.all:
        (out / "all").mkdir(exist_ok=True)
        keys = win[["pid", "aspect"]].drop_duplicates().itertuples(index=False)
        dpi, fm = a.dpi, a.formats
        a.dpi, a.formats = a.all_dpi, ["png"]
        for pid, aspect in keys:
            make_figure([(int(pid), aspect)], win, asp, man, a, out / "all" / f"{pid}_{aspect}", labels=False)
        a.dpi, a.formats = dpi, fm
        print(f"[loc] per-aspect figures -> {out / 'all'}")


if __name__ == "__main__":
    main()
