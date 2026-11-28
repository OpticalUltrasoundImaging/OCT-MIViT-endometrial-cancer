"""
Step 5b - one localisation figure per aspect (every specimen, both aspects).

Layout per figure (top to bottom): en face image (C-scan, depth slice of the volume), window score along the
pull-back, and eight B-scans (the one at the highest-scoring window framed in red). Drawing is done by
32_plot_localization.py (layout "enface-score-bscan"); this script only loops over the aspects.

Two modes
    full     the whole aspect; gaps between acquisition segments appear as white columns in the en face row
    segment  the longest continuous acquisition segment of the aspect; if it is longer than --cap B-scans,
             a stretch of --cap B-scans centred on the highest-scoring window is shown

    python scripts/34_per_case_figures.py --run runs/winmil/final_W32_concat_BRAU --mode full
    python scripts/34_per_case_figures.py --run runs/winmil/final_W32_concat_BRAU --mode segment --cap 1200
    python scripts/34_per_case_figures.py --run ... --mode segment --cases 66:posterior 49:posterior

Outputs (default <run>/figures/per_case/<mode>/):
    <pid>_<aspect>.png                (full)
    <pid>_<aspect>_<first>-<last>.png (segment)
    index.csv  pid, aspect, ground truth, aspect probability, frame range, number of B-scans, file
Existing figures are skipped, so an interrupted run can simply be restarted. --workers runs aspects in parallel.
"""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from winmil.config import resolve_path

_spec = importlib.util.spec_from_file_location("loc", Path(__file__).with_name("32_plot_localization.py"))
loc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loc)


def segment_range(man, win, pid, aspect, cap):
    """Longest run of consecutive frames; trimmed to `cap` B-scans around the highest-scoring window."""
    f = np.sort(man[(man.pid == pid) & (man.aspect == aspect)].frame.values)
    seg = max(np.split(f, np.where(np.diff(f) > 1)[0] + 1), key=len)
    lo, hi = int(seg[0]), int(seg[-1])
    if cap and hi - lo + 1 > cap:
        g = win[(win.pid == pid) & (win.aspect == aspect) & (win.frame_start >= lo) & (win.frame_end <= hi)]
        pk = g.loc[g.prob.idxmax()]
        c = int(0.5 * (pk.frame_start + pk.frame_end))
        lo = min(max(lo, c - cap // 2), hi - cap + 1)
        hi = lo + cap - 1
    return lo, hi


_G = {}


def _init(run):
    win, asp, _ = loc.load_scores(run)
    man = pd.read_csv(resolve_path("data/manifest.csv"), usecols=["pid", "aspect", "frame", "rel_path"])
    _G.update(win=win, asp=asp, man=man)


def _draw(job):
    case, out_base, a = job
    loc.make_figure([case], _G["win"], _G["asp"], _G["man"], a, out_base, labels=False)
    return str(out_base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with seed_*/window_scores.csv")
    ap.add_argument("--mode", choices=["full", "segment"], default="segment")
    ap.add_argument("--cap", type=int, default=1200, help="segment mode: maximum number of B-scans shown")
    ap.add_argument("--cases", nargs="*", default=None, help="pid:aspect (default: every aspect of the run)")
    ap.add_argument("--n-bscans", type=int, default=8)
    ap.add_argument("--panel-height", type=float, default=2.9, help="inches")
    ap.add_argument("--width", type=float, default=7.16, help="inches")
    ap.add_argument("--dpi", type=int, default=250)
    ap.add_argument("--enface-rows", type=int, nargs=2, default=[50, 65], help="depth rows averaged for the C-scan")
    ap.add_argument("--formats", nargs="+", default=["png"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true", help="redraw figures that already exist")
    ap.add_argument("--out", default=None, help="default <run>/figures/per_case/<mode>")
    args = ap.parse_args()

    a = argparse.Namespace(n_bscans=args.n_bscans, image="gray", width=args.width, panel_height=args.panel_height,
                           dpi=args.dpi, enface=True, enface_rows=args.enface_rows, formats=args.formats,
                           layout="enface-score-bscan")
    out = resolve_path(args.out) if args.out else resolve_path(args.run) / "figures" / "per_case" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    _init(args.run)
    win, asp, man = _G["win"], _G["asp"], _G["man"]

    if args.cases:
        keys = [(int(c.split(":")[0]), c.split(":")[1]) for c in args.cases]
    else:
        keys = [tuple(k) for k in win[["pid", "aspect"]].drop_duplicates().sort_values(["pid", "aspect"]).values]

    rows, jobs = [], []
    for pid, aspect in keys:
        pid = int(pid)
        if args.mode == "segment":
            lo, hi = segment_range(man, win, pid, aspect, args.cap)
            case, name = (pid, aspect, (lo, hi)), f"{pid}_{aspect}_{lo}-{hi}"
            n = int(((man.pid == pid) & (man.aspect == aspect) & man.frame.between(lo, hi)).sum())
        else:
            fr = man[(man.pid == pid) & (man.aspect == aspect)].frame
            lo, hi, n = int(fr.min()), int(fr.max()), len(fr)
            case, name = (pid, aspect), f"{pid}_{aspect}"
        g = win[(win.pid == pid) & (win.aspect == aspect)]
        rows.append({"pid": pid, "aspect": aspect, "label_aspect": int(g.label_aspect.iat[0]),
                     "label_specimen": int(asp.loc[(pid, aspect), "label_specimen"]),
                     "p_aspect": round(float(asp.loc[(pid, aspect), "p_aspect"]), 3),
                     "first_frame": lo, "last_frame": hi, "n_bscans": n, "file": f"{name}.{args.formats[0]}"})
        if args.overwrite or not (out / f"{name}.{args.formats[0]}").exists():
            jobs.append((case, out / name, a))

    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"[per-case] {len(keys)} aspects, {len(jobs)} to draw -> {out}")
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.run,)) as ex:
            for i, f in enumerate(ex.map(_draw, jobs), 1):
                print(f"  [{i}/{len(jobs)}] {Path(f).name}")
    else:
        for i, j in enumerate(jobs, 1):
            print(f"  [{i}/{len(jobs)}] {Path(_draw(j)).name}")


if __name__ == "__main__":
    main()
