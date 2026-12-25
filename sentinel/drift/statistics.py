"""Two-sample distribution measures used for windowed monitoring."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _histograms(ref, cur, bins: int):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # binary or constant feature
        values = np.union1d(ref, cur)
        if len(values) == 1:
            return np.array([1.0]), np.array([1.0])
        edges = np.r_[values[0] - 1, (values[1:] + values[:-1]) / 2, values[-1] + 1][: bins + 1]
    edges[0], edges[-1] = -np.inf, np.inf
    p, q = np.histogram(ref, edges)[0] + 0.5, np.histogram(cur, edges)[0] + 0.5
    return p / p.sum(), q / q.sum()


def psi(ref, cur, bins: int = 10) -> float:
    p, q = _histograms(ref, cur, bins)
    return float(np.sum((q - p) * np.log(q / p)))


def js_divergence(ref, cur, bins: int = 10) -> float:
    """Jensen-Shannon divergence in bits, between 0 and 1."""
    p, q = _histograms(ref, cur, bins)
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def wasserstein(ref, cur) -> float:
    """Wasserstein-1 distance divided by the reference standard deviation."""
    scale = float(np.std(ref)) or 1.0
    return float(stats.wasserstein_distance(ref, cur) / scale)


def ks_test(ref, cur) -> tuple[float, float]:
    r = stats.ks_2samp(ref, cur, method="asymp")
    return float(r.statistic), float(r.pvalue)


def psi_level(value: float) -> str:
    """Common industry rule of thumb, not a significance test."""
    return "stable" if value < 0.1 else "moderate" if value < 0.25 else "major"


def compare(ref, cur) -> dict[str, float | str]:
    value = psi(ref, cur)
    statistic, p = ks_test(ref, cur)
    return {
        "psi": round(value, 4),
        "js": round(js_divergence(ref, cur), 4),
        "wasserstein": round(wasserstein(ref, cur), 4),
        "ks": round(statistic, 4),
        "ks_p": float(f"{p:.3g}"),
        "level": psi_level(value),
    }
