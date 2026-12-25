"""Classification metrics in plain numpy (checked against scikit-learn in the tests)."""

from __future__ import annotations

import numpy as np


def _curve(y: np.ndarray, p: np.ndarray):
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]  # keep one point per tied score
    tp = np.cumsum(y)[last].astype(float)
    return tp, 1.0 + last - tp, p[last]


def pr_auc(y, p) -> float:
    """Average precision. NaN when there are no positives, because it is undefined."""
    y, p = np.asarray(y), np.asarray(p, float)
    if y.sum() == 0:
        return float("nan")
    tp, fp, _ = _curve(y, p)
    recall = np.r_[0.0, tp / tp[-1]]
    return float(np.sum(np.diff(recall) * tp / (tp + fp)))


def roc_auc(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p, float)
    if y.sum() in (0, len(y)):
        return float("nan")
    tp, fp, _ = _curve(y, p)
    return float(np.trapezoid(np.r_[0, tp] / tp[-1], np.r_[0, fp] / fp[-1]))


def pr_curve(y, p, points: int = 100) -> dict[str, list[float]]:
    tp, fp, thr = _curve(np.asarray(y), np.asarray(p, float))
    recall, precision = tp / max(tp[-1], 1), tp / (tp + fp)
    # Even steps in recall. Even steps in rank would skip the few top scores that matter most.
    idx = (
        np.unique(np.searchsorted(recall, np.linspace(recall[tp > 0][0], 1, points)).clip(0, len(tp) - 1))
        if tp[-1]
        else np.array([len(tp) - 1])
    )
    return {
        "recall": np.round(recall[idx], 4).tolist(),
        "precision": np.round(precision[idx], 4).tolist(),
        "threshold": np.round(thr[idx], 5).tolist(),
    }


def recall_at_fpr(y, p, max_fpr: float = 0.01) -> float:
    y = np.asarray(y)
    if y.sum() in (0, len(y)):
        return float("nan")
    tp, fp, _ = _curve(y, np.asarray(p, float))
    ok = fp / fp[-1] <= max_fpr
    return float(tp[ok].max() / tp[-1]) if ok.any() else 0.0


def precision_at_capacity(y, p, capacity: float = 0.02) -> float:
    """Precision among the top ``capacity`` share of scores (what a review team would see)."""
    y, p = np.asarray(y), np.asarray(p, float)
    k = max(1, round(len(y) * capacity))
    return float(y[np.argsort(-p, kind="mergesort")[:k]].mean())


def calibration_curve(y, p, bins: int = 10) -> dict[str, list[float]]:
    y, p = np.asarray(y), np.asarray(p, float)
    # Quantile-style log bins: fraud scores concentrate near zero.
    edges = np.r_[0, np.geomspace(0.002, 1.0, bins)]
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [(p[which == b].mean(), y[which == b].mean(), int((which == b).sum()))
            for b in range(bins) if (which == b).any()]  # fmt: skip
    return {
        "predicted": [round(float(r[0]), 5) for r in rows],
        "observed": [round(float(r[1]), 5) for r in rows],
        "count": [r[2] for r in rows],
    }


def expected_calibration_error(y, p) -> float:
    c = calibration_curve(y, p)
    n = np.array(c["count"], float)
    gap = np.abs(np.array(c["predicted"]) - np.array(c["observed"]))
    return float((n * gap).sum() / n.sum())


def confusion(y, flagged) -> dict[str, int]:
    y, f = np.asarray(y).astype(bool), np.asarray(flagged).astype(bool)
    return {
        "tp": int((y & f).sum()), "fp": int((~y & f).sum()),
        "fn": int((y & ~f).sum()), "tn": int((~y & ~f).sum()),
    }  # fmt: skip


def threshold_metrics(y, flagged) -> dict[str, float]:
    c = confusion(y, flagged)
    tp, fp, fn, tn = (float(c[k]) for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mcc": float((tp * tn - fp * fn) / denom) if denom else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def evaluate(y, p, flagged) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p, float)
    return {
        "pr_auc": pr_auc(y, p),
        "roc_auc": roc_auc(y, p),
        "recall_at_1pct_fpr": recall_at_fpr(y, p),
        "precision_at_2pct_capacity": precision_at_capacity(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
        **threshold_metrics(y, flagged),
    }
