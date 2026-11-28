"""
YAML config loading with inheritance and command-line overrides.

A config file may contain a top-level key ``_base_`` naming another YAML file
(relative to the current file).  The base is loaded first and the current file
is deep-merged on top, so experiment files only need to state what changes.

Command-line overrides use dotted keys, e.g.::

    python scripts/30_run_winmil.py --config configs/mil/final.yaml \
        --set windows.window=64 clinical.use=false

Values are parsed with ``yaml.safe_load`` so ``true``, ``1e-4``, ``[1,2]`` work.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


import re

_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _fix_numbers(x):
    """YAML 1.1 reads '1e-4' (no dot) as a string; convert such values to float everywhere."""
    if isinstance(x, dict):
        return {k: _fix_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_fix_numbers(v) for v in x]
    if isinstance(x, str) and _FLOAT_RE.match(x.strip()):
        return float(x)
    return x


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("_base_", None)
    if base_name:
        base_path = (path.parent / base_name).resolve()
        base = _load_yaml_with_base(base_path)
        cfg = deep_update(base, cfg)
    return cfg


def set_by_dotted(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def get_by_dotted(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    d = cfg
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            val = yaml.safe_load(v)
        except yaml.YAMLError as e:
            raise ValueError(f"cannot parse override {item!r}: {e}") from None
        set_by_dotted(cfg, k.strip(), val)
    return cfg


def load_config(path: str | os.PathLike, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    path = Path(path).resolve()
    cfg = _load_yaml_with_base(path)
    cfg = _fix_numbers(apply_overrides(cfg, overrides))
    cfg.setdefault("_meta_", {})["config_path"] = str(path)
    return cfg


def project_root() -> Path:
    """Repository root (the folder that contains winmil/)."""
    return Path(__file__).resolve().parent.parent


def resolve_path(p: str | os.PathLike) -> Path:
    """Relative paths in configs are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else (project_root() / p)


def dump_config(cfg: Dict[str, Any], out_path: str | os.PathLike) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), f, sort_keys=False)
