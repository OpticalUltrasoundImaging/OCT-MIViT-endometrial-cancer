"""Free-disk-space guard: fail early with a clear message instead of a crash mid-run."""
import shutil
from pathlib import Path


def check_free_space(path, min_gb: float = 2.0, warn_gb: float = 10.0, what: str = "this run") -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 2 ** 30
    if free < min_gb:
        raise OSError(28, f"Only {free:.1f} GB free on the drive holding {path}; {what} needs at least "
                          f"{min_gb:.0f} GB. Free up space (see README 'Disk space') and re-run - it resumes.")
    if free < warn_gb:
        print(f"[disk] WARNING: only {free:.1f} GB free on the drive holding {path}")
    return free
