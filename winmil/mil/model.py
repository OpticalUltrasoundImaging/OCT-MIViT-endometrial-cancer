"""
WinMIL: window-based multiple-instance learning with a linear window classifier.

For one held-out specimen (leave-one-specimen-out fold):
  1. every training window, [mean embedding ; clinical variables x weight], inherits the label of its aspect
  2. features are z-scored on the training windows; an L2 logistic regression (class-balanced) scores each window
  3. aspect score = mean of the top 25% window scores (a smooth max: one suspicious region is enough)
  4. a Platt sigmoid, fitted on out-of-fold aspect scores of an inner 4-fold specimen-grouped CV of the training
     specimens, turns the aspect score into a probability
  5. steps 2-4 are repeated for every C in the grid and the calibrated probabilities are averaged (no selection)
The specimen probability is the mean of its two aspects.  The seed only changes the inner CV partition.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .windows import Aspect


def aggregate(s: np.ndarray, how: str = "top25") -> float:
    q = np.sort(s)[::-1]
    if how == "max":
        return float(q[0])
    if how == "top25":
        return float(q[:max(1, int(math.ceil(0.25 * len(q))))].mean())
    if how == "mean":
        return float(s.mean())
    raise ValueError(f"aggregation must be top25 | max | mean, got {how!r}")


class WinMIL:
    def __init__(self, aspects: List[Aspect], meta: Optional[np.ndarray], c_grid: Sequence[float],
                 aggregation: str = "top25", inner_folds: int = 4, max_iter: int = 5000):
        """meta: (n_aspects, n_clinical) already scaled for the current fold (or None)."""
        self.aspects, self.meta = aspects, meta
        self.c_grid, self.aggregation = list(c_grid), aggregation
        self.inner_folds, self.max_iter = inner_folds, max_iter
        self.ya = np.array([a.label_aspect for a in aspects])
        self.pids = np.array([a.pid for a in aspects])

    def _design(self, idx):
        Xs = [np.hstack([self.aspects[i].windows, np.repeat(self.meta[i][None], len(self.aspects[i].windows), 0)])
              if self.meta is not None else self.aspects[i].windows for i in idx]
        y = np.concatenate([[self.ya[i]] * len(self.aspects[i].windows) for i in idx])
        return Xs, y

    def window_scores(self, tr: np.ndarray, te: np.ndarray, C: float) -> List[np.ndarray]:
        """Fit on the windows of aspects `tr`; return the decision value of every window of each aspect in `te`."""
        Xtr, ytr = self._design(tr)
        Xtr = np.vstack(Xtr)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=C, max_iter=self.max_iter, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        Xte, _ = self._design(te)
        return [clf.decision_function(sc.transform(x)) for x in Xte]

    def predict_fold(self, tr: np.ndarray, te: np.ndarray, seed: int) -> Dict:
        """Calibrated P(malignant) of the aspects in `te` (C-ensemble) and their window scores (middle C)."""
        cv = StratifiedGroupKFold(self.inner_folds, shuffle=True, random_state=seed)
        oof = {C: np.zeros(len(tr)) for C in self.c_grid}
        for itr, iva in cv.split(tr, self.ya[tr], groups=self.pids[tr]):
            for C in self.c_grid:
                oof[C][iva] = [aggregate(v, self.aggregation) for v in self.window_scores(tr[itr], tr[iva], C)]
        prob = np.zeros((len(self.c_grid), len(te)))
        profile = None
        for k, C in enumerate(self.c_grid):
            platt = LogisticRegression(C=1e4, max_iter=1000).fit(oof[C][:, None], self.ya[tr])
            sc = self.window_scores(tr, te, C)
            prob[k] = [platt.predict_proba([[aggregate(v, self.aggregation)]])[0, 1] for v in sc]
            if k == len(self.c_grid) // 2:
                profile = sc
        return {"prob": prob.mean(0), "window_scores": profile, "inner": self._inner_metrics(tr, oof)}

    def _inner_metrics(self, tr: np.ndarray, oof: Dict) -> Dict[str, float]:
        """Inner-CV performance on the training specimens only (used for nested model selection).
        Out-of-fold aspect scores -> specimen score = mean of its aspects; AUC averaged over the C grid."""
        from sklearn.metrics import roc_auc_score
        ys = np.array([self.aspects[i].label_specimen for i in tr])
        pid = self.pids[tr]
        u = np.unique(pid)
        y_sp = np.array([ys[pid == p][0] for p in u])
        auc_sp, auc_as = [], []
        for C in self.c_grid:
            s_sp = np.array([oof[C][pid == p].mean() for p in u])
            auc_sp.append(roc_auc_score(y_sp, s_sp))
            auc_as.append(roc_auc_score(self.ya[tr], oof[C]))
        return {"inner_auc_specimen": float(np.mean(auc_sp)), "inner_auc_aspect": float(np.mean(auc_as))}
