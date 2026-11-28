"""Bootstrap confidence intervals and summary helpers."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 1337,
) -> dict[str, float]:
    """Mean with percentile bootstrap 95% CI."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        means.append(float(sample.mean()))
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return {
        "mean": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(arr.size),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def normalize_recovery(
    patched_ld: float,
    clean_ld: float,
    corrupt_ld: float,
) -> float:
    """Normalized logit-diff recovery: 0 = no effect, 1 = full recovery.

    recovery = (patched - corrupt) / (clean - corrupt)
    """
    denom = clean_ld - corrupt_ld
    if abs(denom) < 1e-8:
        return float("nan")
    return (patched_ld - corrupt_ld) / denom


def safe_mean(values: Sequence[float]) -> float:
    arr = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(arr)) if arr else float("nan")
