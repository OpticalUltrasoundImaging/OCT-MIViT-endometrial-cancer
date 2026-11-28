"""
Step 5c - one figure per selected aspect: C-scan / window score / top-3 B-scans, all three rows the same height.

Each case is restricted to one continuous acquisition segment (no cap). The three B-scans are the centres of the
three highest-scoring windows inside that segment (kept at least --min-sep of the segment length apart so they are
not the same lesion three times); they are drawn in pull-back order, the highest one framed in red.

    python scripts/35_selected_case_figures.py --run runs/winmil/final_W32_concat_BRAU \
        --data-root ../Fresh_Codebase_Iq/data \
        --cases 58:posterior:71-1428 37:posterior:1271-1728 35:anterior:31-1168 48:anterior:71-1478 49:posterior:71-1528

pid:aspect without a range = the longest continuous segment (first one on ties).
Outputs <out>/<pid>_<aspect>_<first>-<last>.{png,pdf}
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from winmil.config import resolve_path

_spec = importlib.util.spec_from_file_location("loc", Path(__file__).with_name("32_plot_localization.py"))
loc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loc)

RED, GREY = "#c0392b", "0.55"


def longest_segment(man, pid, aspect):
    f = np.sort(man[(man.pid == pid) & (man.aspect == aspect)].frame.values)
    seg = max(np.split(f, np.where(np.diff(f) > 1)[0] + 1), key=len)   # max() keeps the first on ties
    return int(seg[0]), int(seg[-1])


def top_frames(g, frames, k, min_sep):
    """Centres of the k highest-scoring windows, greedily kept >= min_sep frames apart."""
    picks = []
    for _, r in g.sort_values("prob", ascending=False).iterrows():
        c = 0.5 * (r.frame_start + r.frame_end)
        if all(abs(c - q[0]) >= min_sep for q in picks):
            picks.append((c, float(r.prob)))
        if len(picks) == k:
            break
    out = [(int(frames[np.argmin(np.abs(frames - c))]), p) for c, p in picks]
    best = out[0][0]
    out.sort()
    return out, [fr for fr, _ in out].index(best)


def draw(case, win, asp, man, data_root, a, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from matplotlib.patches import ConnectionPatch
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    pid, aspect, (lo, hi) = case
    g_all = win[(win.pid == pid) & (win.aspect == aspect)].sort_values("frame_start")
    q = np.sort(g_all.prob.values)[::-1]
    thr = q[max(1, int(np.ceil(0.25 * len(q)))) - 1]                   # top-25% of the whole aspect
    g = g_all[(g_all.frame_start >= lo) & (g_all.frame_end <= hi)]
    m = man[(man.pid == pid) & (man.aspect == aspect) & man.frame.between(lo, hi)].sort_values("frame")
    frames = m.frame.values
    centers = 0.5 * (g.frame_start.values + g.frame_end.values)
    p = g.prob.values
    lab = int(g_all.label_aspect.iat[0])
    pa = float(asp.loc[(pid, aspect), "p_aspect"])
    col = RED if lab == 1 else "#2c6fbb"
    chosen, k_peak = top_frames(g, frames, a.n_bscans, a.min_sep * (hi - lo + 1))

    # rows: C-scan | score | (x-label gap) | B-scans  -- the three image/plot rows share one height
    row = a.row_height
    spacer, gap, head, foot = 0.12, 0.52, 0.36, 0.22
    H = head + 3 * row + spacer + gap + foot
    fig = plt.figure(figsize=(a.width, H))
    gs = GridSpec(5, 1, figure=fig, height_ratios=[row, spacer, row, gap, row], hspace=0.0,
                  left=0.085, right=0.985, top=1 - head / H, bottom=foot / H)
    axe = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[2])

    # --- window score
    top = p >= thr
    ax.fill_between(centers, 0, p, where=top, color=col, alpha=0.16, lw=0)
    ax.plot(centers[top], np.full(top.sum(), 0.015), "|", color=col, ms=4, mew=1.0)
    if g.prob_sd.notna().any():
        sd = g.prob_sd.fillna(0).values
        ax.fill_between(centers, np.clip(p - sd, 0, 1), np.clip(p + sd, 0, 1), color=col, alpha=0.18, lw=0)
    ax.plot(centers, p, color=col, lw=1.4)
    ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlim(frames.min(), frames.max()); ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("window\nscore", fontsize=7)
    ax.set_xlabel("B-scan index along the pull-back", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # --- C-scan
    E, f0 = loc.build_enface(m, data_root / "DS_singleChannel", a.enface_rows)
    axe.imshow(np.ma.masked_invalid(E), cmap="gray", aspect="auto", interpolation="nearest",
               extent=(f0 - 0.5, f0 + E.shape[1] - 0.5, E.shape[0], 0))
    axe.set_xlim(frames.min(), frames.max())
    axe.set_xticks([]); axe.set_yticks([])
    axe.set_ylabel("C-scan", fontsize=7)
    for s in axe.spines.values():
        s.set_linewidth(0.5); s.set_edgecolor("0.5")

    # --- B-scans
    bs = GridSpecFromSubplotSpec(1, a.n_bscans, subplot_spec=gs[4], wspace=0.06)
    for j, (fr, _) in enumerate(chosen):
        pk = j == k_peak
        c, lw, ls = (RED, 0.9, "-") if pk else (GREY, 0.6, "--")
        axi = fig.add_subplot(bs[0, j])
        rel = m.loc[m.frame == fr, "rel_path"].iat[0].replace("\\", "/")
        img = loc.read_img(data_root / "DS_singleChannel" / rel, "gray")
        axi.imshow(img, cmap="gray", aspect="auto", interpolation="lanczos")
        axi.set_xticks([]); axi.set_yticks([])
        for s in axi.spines.values():
            s.set_edgecolor(RED if pk else "0.6"); s.set_linewidth(1.6 if pk else 0.5)
        sc = float(np.interp(fr, centers, p))
        axi.set_xlabel(f"#{fr}  ({sc:.2f})", labelpad=1.5, fontsize=6.5, color=RED if pk else "0.25",
                       fontweight="bold" if pk else "normal")
        ax.plot([fr], [sc], "o", ms=2.8, color=RED if pk else "0.3", zorder=5)
        ax.plot([fr, fr], [0, 1.02], color=RED if pk else "0.6", lw=0.5, ls=ls, zorder=1)
        axe.axvline(fr, color=RED if pk else "#f1c40f", lw=0.9 if pk else 0.7, ls=ls)
        fig.add_artist(ConnectionPatch(xyA=(0.5, 1.0), coordsA=axi.transAxes, xyB=(fr, 0.0),
                                       coordsB=ax.transData, color=c, lw=lw, ls=ls))
        fig.add_artist(ConnectionPatch(xyA=(fr, E.shape[0]), coordsA=axe.transData, xyB=(fr, 1.02),
                                       coordsB=ax.transData, color=c, lw=0.6, ls=ls))

    truth = "malignant" if lab == 1 else "benign"
    axe.annotate(f"Specimen {pid}, {aspect}  |  ground truth: {truth}  |  predicted P(malignant) = {pa:.2f}",
                 xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                 fontsize=8, fontweight="bold", ha="left", va="bottom")
    for ext in a.formats:
        fig.savefig(f"{out_base}.{ext}", dpi=a.dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", default="data", help="folder with manifest.csv and DS_singleChannel/")
    ap.add_argument("--cases", nargs="+", required=True, help="pid:aspect[:first-last]")
    ap.add_argument("--n-bscans", type=int, default=3)
    ap.add_argument("--min-sep", type=float, default=0.12, help="min distance between picked B-scans (fraction of segment)")
    ap.add_argument("--row-height", type=float, default=1.1, help="inches, same for C-scan, score and B-scan rows")
    ap.add_argument("--width", type=float, default=7.16)
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--enface-rows", type=int, nargs=2, default=[50, 65])
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data_root = resolve_path(a.data_root).resolve()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    win, asp, _ = loc.load_scores(a.run)
    man = pd.read_csv(data_root / "manifest.csv", usecols=["pid", "aspect", "frame", "rel_path"])
    for c in a.cases:
        f = c.split(":")
        pid, aspect = int(f[0]), f[1]
        rng = tuple(int(x) for x in f[2].split("-")) if len(f) > 2 else longest_segment(man, pid, aspect)
        name = f"{pid}_{aspect}_{rng[0]}-{rng[1]}"
        draw((pid, aspect, rng), win, asp, man, data_root, a, out / name)
        print(f"  {name}")


if __name__ == "__main__":
    main()
