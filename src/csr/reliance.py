"""How much a classifier's predictions follow a shortcut instead of the anatomy.

Everything here takes predictions, not models, so it is independent of the framework and can
be tested against classifiers whose behaviour is known exactly.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def flip_rate(pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Fraction of pairs whose prediction changes when only the shortcut changes."""
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    if pred_a.shape != pred_b.shape or pred_a.size == 0:
        raise ValueError("need two equal, non-empty prediction arrays")
    return float(np.mean(pred_a != pred_b))


def shortcut_following_rate(pred_cf: np.ndarray, state_cf: np.ndarray,
                            labels: np.ndarray) -> float:
    """Fraction of counterfactual images predicted as the class the shortcut points at.

    Every counterfactual state must point at a wrong class, otherwise following the
    shortcut and being right cannot be told apart.
    """
    pred_cf, state_cf, labels = map(np.asarray, (pred_cf, state_cf, labels))
    if not (pred_cf.shape == state_cf.shape == labels.shape) or pred_cf.size == 0:
        raise ValueError("need three equal, non-empty arrays")
    if np.any(state_cf == labels):
        raise ValueError("a counterfactual state equals its label")
    return float(np.mean(pred_cf == state_cf))


def clustered_bootstrap(stat: Callable[[np.ndarray], float], groups: np.ndarray,
                        n_boot: int = 2000, level: float = 0.95,
                        rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Percentile interval for `stat`, resampling whole groups (patients) with replacement.

    `stat` receives an index array into the original samples and returns a number.
    Resampling images instead of patients would understate the interval, because images
    from one patient are not independent.
    """
    rng = rng or np.random.default_rng()
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if uniq.size < 2:
        raise ValueError("need at least two groups")
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = np.empty(n_boot)
    for i in range(n_boot):
        drawn = rng.choice(uniq, size=uniq.size, replace=True)
        vals[i] = stat(np.concatenate([members[g] for g in drawn]))
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(vals, [alpha, 1.0 - alpha])
    return float(lo), float(hi)
