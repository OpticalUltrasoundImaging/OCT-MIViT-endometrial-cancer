"""
Window-construction illustration: a C-scan chunk (top) and the same B-scans as an isometric stack (bottom),
with a few consecutive sliding windows (W B-scans, stride S) marked on both.

    python scripts/36_window_construction_figure.py --data-root ../Fresh_Codebase_Iq/data \
        --case 37:posterior --first-window 1475 --out figures/window_construction

The chunk shown runs from --pad frames before the first marked window to --pad frames after the last one.
Outputs <out>.{png,pdf,svg}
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

COLORS = ["#c0392b", "#e67e22", "#2c6fbb", "#27ae60", "#8e44ad"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data", help="folder with manifest.csv and DS_singleChannel/")
    ap.add_argument("--case", default="37:posterior")
    ap.add_argument("--first-window", type=int, default=1475, help="first frame of the first marked window")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--n-windows", type=int, default=3)
    ap.add_argument("--pad", type=int, default=8, help="extra B-scans shown before/after the marked windows")
    ap.add_argument("--every", type=int, default=1, help="draw every n-th B-scan in the stack")
    ap.add_argument("--dx", type=float, default=0.07, help="stack spacing per B-scan (data units)")
    ap.add_argument("--lat", type=float, nargs=2, default=[1.1, 0.75], help="isometric lateral axis vector")
    ap.add_argument("--depth", type=float, default=1.0, help="B-scan height in the stack (data units)")
    ap.add_argument("--enface-rows", type=int, nargs=2, default=[50, 65])
    ap.add_argument("--width", type=float, default=7.16)
    ap.add_argument("--fs", type=float, default=1.0, help="font-size scale")
    ap.add_argument("--short-labels", action="store_true", help="label windows x_k only (no B-scan ranges)")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf", "svg"])
    ap.add_argument("--out", default="figures/window_construction")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from matplotlib.transforms import Affine2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "mathtext.fontset": "dejavuserif"})

    data_root = resolve_path(a.data_root).resolve()
    pid, aspect = int(a.case.split(":")[0]), a.case.split(":")[1]
    man = pd.read_csv(data_root / "manifest.csv", usecols=["pid", "aspect", "frame", "rel_path"])
    wins = [(a.first_window + i * a.stride, a.first_window + i * a.stride + a.window - 1) for i in range(a.n_windows)]
    f0, f1 = wins[0][0] - a.pad, wins[-1][1] + a.pad
    m = man[(man.pid == pid) & (man.aspect == aspect) & man.frame.between(f0, f1)].sort_values("frame")
    if len(m) != f1 - f0 + 1:
        print(f"[warn] {f1 - f0 + 1 - len(m)} frames missing in {f0}-{f1} (gap in the pull-back?)")
    img_dir = data_root / "DS_singleChannel"
    X = lambda fr: (fr - f0) * a.dx                       # pull-back position -> x (shared by both rows)
    L = (f1 - f0 + 1) * a.dx
    lx, ly = a.lat
    Xc = lambda fr: X(fr) + 0.5 * lx                    # C-scan sits over the middle of the stack's top face
    H = a.depth

    # vertical layout (data units): stack at the bottom, window brackets under it, C-scan on top
    br_step = 0.16
    y_br0 = -0.25
    y_stack = 0.0
    y_c0 = y_stack + H + ly + 0.45                       # C-scan bottom
    c_h = 0.9                                            # C-scan height
    y_top = y_c0 + c_h + 0.25 + a.n_windows * 0.0

    fig_w = a.width
    xmin, xmax = -0.45, L + lx + 0.35
    ymin, ymax = y_br0 - br_step * a.n_windows - 0.3, y_top + 0.17 * a.n_windows + 0.2
    fig_h = fig_w * (ymax - ymin) / (xmax - xmin)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal"); ax.axis("off")

    # ---------------- row 1: C-scan chunk
    E, e0 = loc.build_enface(m, img_dir, a.enface_rows)
    ax.imshow(np.ma.masked_invalid(E), cmap="gray", aspect="auto", interpolation="nearest",
              extent=(Xc(e0), Xc(e0 + E.shape[1]), y_c0, y_c0 + c_h), zorder=1)
    ax.add_patch(Rectangle((Xc(f0), y_c0), L, c_h, fill=False, lw=0.6, ec="0.4", zorder=2))
    ax.text(Xc(f0) - 0.12, y_c0 + c_h / 2, "C-scan", rotation=90, ha="right", va="center", fontsize=8 * a.fs)
    for i, (s, e) in enumerate(wins):                    # nested insets so overlapping windows stay readable
        ins = 0.035 * i
        ax.add_patch(Rectangle((Xc(s), y_c0 + ins), X(e + 1) - X(s), c_h - 2 * ins, fill=False,
                               ec=COLORS[i], lw=1.6, zorder=3))
        ax.text(Xc(s) + 0.5 * (X(e + 1) - X(s)), y_c0 + c_h + 0.05 + 0.17 * i,
                rf"$\mathbf{{x}}_{{k{'+' + str(i) if i else ''}}}$" + ("" if a.short_labels else f": B-scans {s}–{e}"),
                color=COLORS[i], ha="center", va="bottom", fontsize=7 * a.fs)
    ax.text(Xc(f0) + L / 2, y_c0 + c_h + 0.05 + 0.17 * a.n_windows + 0.06,
            f"W = {a.window} B-scans,  stride = {a.stride}", ha="center", va="bottom", fontsize=9 * a.fs,
            fontweight="bold")

    # ---------------- row 2: isometric stack of the same B-scans
    def frame_poly(fr):
        x0 = X(fr)
        return np.array([[x0, y_stack], [x0 + lx, y_stack + ly], [x0 + lx, y_stack + ly + H], [x0, y_stack + H]])

    edge_col = {}
    for i, (s, e) in enumerate(wins):                    # first/last frame of each window get its colour
        edge_col.setdefault(s, COLORS[i]); edge_col[e] = COLORS[i]
    frames = m.frame.values
    draw = [fr for j, fr in enumerate(frames) if j % a.every == 0 or fr in edge_col or fr == frames[-1]]
    for fr in draw:                                       # back (first) to front (last)
        img = loc.read_img(img_dir / m.loc[m.frame == fr, "rel_path"].iat[0].replace("\\", "/"), "gray")
        tr = Affine2D(np.array([[lx, 0, X(fr)], [ly, H, y_stack], [0, 0, 1]])) + ax.transData
        im = ax.imshow(img, cmap="gray", extent=(0, 1, 0, 1), interpolation="bilinear", zorder=10)
        im.set_transform(tr)
        c = edge_col.get(fr)
        ax.add_patch(Polygon(frame_poly(fr), closed=True, fill=False, zorder=10.5,
                             ec=c if c else "0.15", lw=1.3 if c else 0.25))
    ax.text(-0.12, y_stack + (H + ly) / 2, "B-scans", rotation=90, ha="right", va="center", fontsize=8 * a.fs)

    # dashed guides C-scan -> stack for each window boundary
    for i, (s, e) in enumerate(wins):
        for fr in (s, e + 1):
            ax.plot([Xc(fr), Xc(fr)], [y_c0, y_stack + H + 0.5 * ly], ls="--", lw=0.6, color=COLORS[i], zorder=11)

    # window brackets under the stack + stride arrow
    for i, (s, e) in enumerate(wins):
        y = y_br0 - br_step * i
        xa, xb = X(s), X(e + 1)
        ax.plot([xa, xa, xb, xb], [y + 0.06, y, y, y + 0.06], color=COLORS[i], lw=1.4)
        ax.text(xb + 0.06, y, rf"$\mathbf{{x}}_{{k{'+' + str(i) if i else ''}}}$", color=COLORS[i],
                fontsize=8 * a.fs, va="center")
    ya = y_br0 - br_step * (a.n_windows - 1) - 0.12              # stride arrow below the last bracket
    if len(wins) > 1:
        ax.annotate("", xy=(X(wins[1][0]), ya), xytext=(X(wins[0][0]), ya),
                    arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.2", shrinkA=0, shrinkB=0))
        ax.text(X(wins[0][0]) + 0.5 * (X(wins[1][0]) - X(wins[0][0])), ya - 0.04, f"stride = {a.stride}",
                ha="center", va="top", fontsize=7 * a.fs)
    xr = X(f1 + 1) + lx                                  # pull-back runs along x: arrow at the stride row, right side
    ax.annotate("", xy=(xr, ya), xytext=(xr - 0.8, ya),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.3", shrinkA=0, shrinkB=0))
    ax.text(xr - 0.4, ya - 0.04, "pull-back", fontsize=6.5 * a.fs, color="0.3", ha="center", va="top")

    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in a.formats:
        fig.savefig(f"{out}.{ext}", dpi=a.dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[win] {out}.{{{','.join(a.formats)}}}  ({len(draw)} B-scans in the stack, frames {f0}-{f1})")


if __name__ == "__main__":
    main()
