"""
Step 1 - self-supervised pre-training of one encoder (grayscale OR pseudo-RGB).

    python scripts/10_train_ssl.py --config configs/ssl/gray.yaml
    python scripts/10_train_ssl.py --config configs/ssl/prgb.yaml
    python scripts/10_train_ssl.py --config configs/ssl/gray.yaml --set train.epochs=2 data.images_per_epoch=2000   # smoke test

Crash protection: training runs in a child process. If it dies (CUDA error, driver reset,
Windows access violation, ...) it is restarted automatically from the last checkpoint
(checkpoints/last.pth is also written every train.checkpoint_every_steps steps).
    --max-restarts 20   (default)   0 = run in this process, no auto-restart
Crashes are logged to runs/ssl/<name>/crash_log.txt.
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import time

import _path  # noqa: F401
from winmil.config import load_config, resolve_path

CHILD_ENV = "WINMIL_SSL_CHILD"


def _stamp(p):
    return os.path.getmtime(p) if os.path.exists(p) else 0.0


def supervise(a):
    cfg = load_config(a.config, a.set)
    run_dir = resolve_path(cfg["output_root"]) / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "checkpoints" / "last.pth"
    log = run_dir / "crash_log.txt"
    cmd = [sys.executable, os.path.abspath(__file__), "--config", a.config, "--max-restarts", "0"]
    if a.set:
        cmd += ["--set", *a.set]
    env = dict(os.environ, **{CHILD_ENV: "1"})

    restarts, no_progress = 0, 0
    while True:
        before = _stamp(last)
        rc = subprocess.run(cmd, env=env).returncode
        if rc == 0:
            print("[supervisor] training finished")
            return 0
        restarts += 1
        progressed = _stamp(last) > before
        no_progress = 0 if progressed else no_progress + 1
        msg = (f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  child exited with code {rc} "
               f"(restart {restarts}/{a.max_restarts}, checkpoint advanced: {progressed})")
        print(f"\n[supervisor] {msg}")
        with open(log, "a") as f:
            f.write(msg + "\n")
        if restarts > a.max_restarts:
            print("[supervisor] too many restarts - giving up")
            return rc
        if no_progress >= 3:
            print("[supervisor] 3 crashes in a row without a new checkpoint - giving up "
                  "(this looks like a reproducible error, not a transient GPU fault)")
            return rc
        print(f"[supervisor] waiting {a.restart_delay}s for the GPU/driver to recover, then resuming ...")
        time.sleep(a.restart_delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.batch_size=64")
    ap.add_argument("--max-restarts", type=int, default=20)
    ap.add_argument("--restart-delay", type=int, default=60, help="seconds")
    a = ap.parse_args()

    if a.max_restarts > 0 and os.environ.get(CHILD_ENV) != "1":
        sys.exit(supervise(a))

    from winmil.ssl.trainer import train_ssl
    train_ssl(load_config(a.config, a.set))


if __name__ == "__main__":   # required on Windows (DataLoader workers use spawn)
    main()
