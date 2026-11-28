"""
Clinical metadata for the MIL meta token - robust feature selection.

Features can be selected in configs/mil/final.yaml (clinical.features) by any of:

    short code      S P M B R G U A          (A = age)
    alias           position parity menopause bmi prior progestin uterus age   (case-insensitive)
    column name     "Uterus length (cm)", "AGE", ...  (case / spaces / punctuation ignored)
    column index    2, 3, ...  (0 = first CSV column)
    all             every clinical column except the ID and position columns
                    (combine with clinical.exclude: [U] to drop some)

New columns added to the CSV later (e.g. "Smoking") work immediately by their column name;
adding a short code / alias for them is optional (FEATURE_ALIASES below).

Scaling, imputation and missing rows are all fitted on the TRAINING specimens of each fold:
    scaling: zscore | minmax | none          (binary 0/1 columns kept as 0/1 if binary: keep)
    missing values  -> training-fold mean (0 after z-scoring) [+ optional missing-indicator columns]
    missing row     -> the other aspect of the same specimen, else training mean (on_missing: impute)
                       or a clear error (on_missing: error)
"""
from __future__ import annotations

import re
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..config import resolve_path

# canonical feature key -> (short code, list of aliases incl. the original column name)
FEATURE_ALIASES: Dict[str, Tuple[str, List[str]]] = {
    "position":  ("S", ["position", "side", "aspect", "position (ant=0, post=1)"]),
    "parity":    ("P", ["parity"]),
    "menopause": ("M", ["menopause", "menopausal", "menopause (pre=0, post=1)"]),
    "bmi":       ("B", ["bmi", "body mass index"]),
    "prior":     ("R", ["prior", "prior invasive procedure", "prior procedure",
                        "prior invasive procedure (no=0, yes=1)"]),
    "progestin": ("G", ["progestin", "progestin (no=0, yes=1)"]),
    "uterus":    ("U", ["uterus", "uterus length", "uterus length (cm)", "uterine length"]),
    "age":       ("A", ["age", "age (years)", "age_years", "patient age"]),
}
ID_ALIASES = ["patientid", "patient id", "patient_id", "pid", "id", "specimen", "specimen id"]


def _norm(s: str) -> str:
    """'Uterus length (cm)' -> 'uteruslengthcm'  (BOM, case, spaces, punctuation ignored)."""
    return re.sub(r"[^a-z0-9]", "", str(s).replace("﻿", "").lower())


# short code (upper-case) -> canonical key
_CODE2KEY = {code: key for key, (code, _) in FEATURE_ALIASES.items()}
# normalised alias -> canonical key
_ALIAS2KEY = {_norm(a): key for key, (_, al) in FEATURE_ALIASES.items() for a in al + [key]}


class Metadata:
    def __init__(self, csv_path: str, features: Union[str, Sequence[Union[str, int]]],
                 exclude: Optional[Sequence[Union[str, int]]] = None,
                 scaling: str = "zscore", binary: str = "keep",
                 missing_indicators: bool = False, on_missing: str = "impute",
                 id_column: Optional[Union[str, int]] = None,
                 position_column: Optional[Union[str, int]] = "auto"):
        df = pd.read_csv(resolve_path(csv_path), encoding="utf-8-sig", skipinitialspace=True)
        df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
        df = df.dropna(how="all").loc[:, [c for c in df.columns if not c.lower().startswith("unnamed")
                                          or df[c].notna().any()]]
        self.csv_path = str(csv_path)
        self.scaling, self.binary_mode = scaling, binary
        self.missing_indicators, self.on_missing = missing_indicators, on_missing
        if scaling not in ("zscore", "minmax", "none"):
            raise ValueError(f"metadata.scaling must be zscore|minmax|none, got {scaling!r}")
        if on_missing not in ("impute", "error"):
            raise ValueError(f"metadata.on_missing must be impute|error, got {on_missing!r}")

        # ---- identify the ID and position columns ------------------------------------
        self.id_col = self._resolve_one(df, id_column) if id_column is not None else self._find_id(df)
        if position_column == "auto":
            self.pos_col = self._find_key(df, "position")
        elif position_column is None:
            self.pos_col = None
        else:
            self.pos_col = self._resolve_one(df, position_column)

        # ---- resolve requested features -> CSV columns --------------------------------
        self.cols = self._resolve_features(df, features)
        if exclude:
            ex = set(self._resolve_features(df, exclude))
            self.cols = [c for c in self.cols if c not in ex]
        if not self.cols:
            raise ValueError("metadata.use is true but no features are left after selection/exclusion. "
                             "Set clinical.use: false for an OCT-only model.")

        # ---- numeric conversion -------------------------------------------------------
        vals = df[self.cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
        for c in self.cols:
            bad = df[c].notna() & vals[c].isna()
            if bad.all() and df[c].notna().any():
                raise ValueError(f"metadata column {c!r} is not numeric (e.g. {df[c].dropna().iat[0]!r}). "
                                 "Encode it as numbers in the CSV (e.g. 0/1 or one column per category).")
            if bad.any():
                warnings.warn(f"metadata column {c!r}: {int(bad.sum())} non-numeric value(s) treated as missing")
        self.is_binary = np.array([set(vals[c].dropna().unique()).issubset({0, 1}) for c in self.cols])

        ids = pd.to_numeric(df[self.id_col], errors="coerce")
        if ids.isna().any():
            raise ValueError(f"ID column {self.id_col!r} has non-numeric entries: "
                             f"{df.loc[ids.isna(), self.id_col].tolist()[:5]}")

        # ---- build (pid, aspect) -> raw vector  [aspect=None if the CSV has no position column]
        self.table: Dict[Tuple[int, Optional[str]], np.ndarray] = {}
        for i in range(len(df)):
            pid = int(ids.iat[i])
            if self.pos_col is not None:
                p = pd.to_numeric(df[self.pos_col].iat[i], errors="coerce")
                s = str(df[self.pos_col].iat[i]).strip().lower()
                aspect = "anterior" if (p == 0 or s.startswith("ant")) else \
                         "posterior" if (p == 1 or s.startswith("post")) else None
            else:
                aspect = None
            key = (pid, aspect)
            if key in self.table:
                warnings.warn(f"duplicate metadata row for {key}; keeping the first")
                continue
            self.table[key] = vals.iloc[i].values.astype(np.float32)

        # identity transform until fit()
        D = len(self.cols)
        self.center = np.zeros(D, np.float32)
        self.scale = np.ones(D, np.float32)
        self.fill = np.zeros(D, np.float32)
        self._warned: set = set()

    # ------------------------------------------------------------------ column resolution
    @staticmethod
    def _find_key(df, key) -> Optional[str]:
        for c in df.columns:
            if _ALIAS2KEY.get(_norm(c)) == key:
                return c
        for c in df.columns:  # looser: column name starts with an alias
            if any(_norm(c).startswith(_norm(a)) for a in FEATURE_ALIASES[key][1] + [key]):
                return c
        return None

    @staticmethod
    def _find_id(df) -> str:
        for c in df.columns:
            if _norm(c) in {_norm(a) for a in ID_ALIASES}:
                return c
        return df.columns[0]

    def _resolve_one(self, df, f) -> str:
        cols = list(df.columns)
        if isinstance(f, (int, np.integer)) and not isinstance(f, bool):
            if not 0 <= f < len(cols):
                raise IndexError(f"metadata column index {f} out of range 0..{len(cols) - 1}: {cols}")
            return cols[int(f)]
        s = str(f).strip()
        if s.lstrip("-").isdigit():
            return self._resolve_one(df, int(s))
        # exact column name (normalised)
        for c in cols:
            if _norm(c) == _norm(s):
                return c
        # short code (single letter) or alias
        key = _CODE2KEY.get(s.upper()) if len(s) <= 2 else None
        key = key or _ALIAS2KEY.get(_norm(s))
        if key:
            c = self._find_key(df, key)
            if c is not None:
                return c
            raise KeyError(f"metadata feature {f!r} means '{key}', but no matching column exists in "
                           f"{self.csv_path}. Columns: {cols}")
        # unique substring match as last resort
        hits = [c for c in cols if _norm(s) and _norm(s) in _norm(c)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise KeyError(f"metadata feature {f!r} is ambiguous: matches {hits}")
        codes = ", ".join(f"{code}={k}" for k, (code, _) in FEATURE_ALIASES.items())
        raise KeyError(f"metadata feature {f!r} not found. Columns: {cols}. Short codes: {codes}")

    def _resolve_features(self, df, features) -> List[str]:
        if isinstance(features, str):
            features = [features] if features.lower() != "all" else ["all"]
        out: List[str] = []
        for f in features:
            if isinstance(f, str) and f.strip().lower() == "all":
                cand = [c for c in df.columns if c not in (self.id_col, self.pos_col)]
            else:
                cand = [self._resolve_one(df, f)]
            for c in cand:
                if c == self.id_col:
                    raise ValueError(f"{c!r} is the specimen ID column and cannot be a feature")
                if c in out:
                    warnings.warn(f"metadata feature {c!r} listed twice; using it once")
                    continue
                out.append(c)
        return out

    # ------------------------------------------------------------------ public API
    @property
    def dim(self) -> int:
        return len(self.cols) * (2 if self.missing_indicators else 1)

    @property
    def feature_names(self) -> List[str]:
        names = list(self.cols)
        if self.missing_indicators:
            names += [f"{c} [missing]" for c in self.cols]
        return names

    def check_coverage(self, pids_aspects: Iterable[Tuple[int, str]]) -> List[Tuple[int, str]]:
        missing = [(p, a) for p, a in pids_aspects if self._raw(p, a) is None]
        if missing and self.on_missing == "error":
            raise KeyError(f"No metadata row for {len(missing)} aspect(s), e.g. {missing[:5]} "
                           f"(set clinical.on_missing: impute to fill them with training means)")
        return missing

    def _raw(self, pid: int, aspect: str) -> Optional[np.ndarray]:
        for key in ((pid, aspect), (pid, None),
                    (pid, "posterior" if aspect == "anterior" else "anterior")):   # same patient, other side
            if key in self.table:
                return self.table[key]
        return None

    def fit(self, pids: Sequence[int]):
        """Imputation and scaling statistics from the training specimens only."""
        pids = set(int(p) for p in pids)
        rows = [v for (p, _), v in self.table.items() if p in pids]
        if not rows:
            raise ValueError("no metadata rows for the training specimens")
        V = np.stack(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(V, 0)
            mean = np.where(np.isnan(mean), 0.0, mean)            # feature missing for every training row
            if self.scaling == "zscore":
                center, scale = mean, np.nanstd(V, 0)
            elif self.scaling == "minmax":
                center, scale = np.nanmin(V, 0), np.nanmax(V, 0) - np.nanmin(V, 0)
            else:
                center, scale = np.zeros_like(mean), np.ones_like(mean)
        center = np.where(np.isnan(center), 0.0, center)
        scale = np.where(~np.isfinite(scale) | (scale < 1e-6), 1.0, scale)  # constant feature in this fold
        if self.binary_mode == "keep":
            center = np.where(self.is_binary, 0.0, center)
            scale = np.where(self.is_binary, 1.0, scale)
        self.fill, self.center, self.scale = (mean.astype(np.float32), center.astype(np.float32),
                                              scale.astype(np.float32))

    def get(self, pid: int, aspect: str) -> np.ndarray:
        v = self._raw(int(pid), aspect)
        if v is None:
            if self.on_missing == "error":
                raise KeyError(f"No metadata row for specimen {pid} {aspect}")
            if (pid, aspect) not in self._warned:
                warnings.warn(f"no metadata for specimen {pid} {aspect}: using training-fold means")
                self._warned.add((pid, aspect))
            v = np.full(len(self.cols), np.nan, np.float32)
        miss = np.isnan(v)
        x = (np.where(miss, self.fill, v) - self.center) / self.scale
        if self.missing_indicators:
            x = np.concatenate([x, miss.astype(np.float32)])
        return x.astype(np.float32)

    def describe(self) -> Dict:
        return {"csv": self.csv_path, "id_column": self.id_col, "position_column": self.pos_col,
                "features": self.feature_names, "binary": [c for c, b in zip(self.cols, self.is_binary) if b],
                "scaling": self.scaling, "binary_mode": self.binary_mode,
                "missing_indicators": self.missing_indicators, "on_missing": self.on_missing}


def build_metadata(mcfg: Dict) -> Optional[Metadata]:
    """Factory used by the training code: returns None when metadata is switched off."""
    if not mcfg.get("use", True):
        return None
    feats = mcfg.get("features", "all")
    if feats is None or (isinstance(feats, (list, tuple)) and len(feats) == 0):
        warnings.warn("clinical.use is true but features is empty -> running WITHOUT metadata")
        return None
    return Metadata(mcfg["csv"], feats, exclude=mcfg.get("exclude"),
                    scaling=mcfg.get("scaling", "zscore"), binary=mcfg.get("binary", "keep"),
                    missing_indicators=mcfg.get("missing_indicators", False),
                    on_missing=mcfg.get("on_missing", "impute"),
                    id_column=mcfg.get("id_column"), position_column=mcfg.get("position_column", "auto"))
