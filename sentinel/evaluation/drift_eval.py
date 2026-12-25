"""Scores detectors and recovery against hidden ground truth. Never imported by models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from sentinel.evaluation.metrics import pr_auc


def rolling_pr_auc(y, p, window: int = 2_500, step: int = 250) -> tuple[np.ndarray, np.ndarray]:
    ends = np.arange(window, len(y) + 1, step)
    return ends, np.array([pr_auc(y[e - window : e], p[e - window : e]) for e in ends])


def detection_quality(
    samples: Sequence[int], onsets: Sequence[int], start: int, stop: int, horizon: int = 8_000
) -> dict[str, Any]:
    """Match alarms to onsets. An alarm that follows no recent onset is a false alarm."""
    delays: list[int] = []
    explained: set[int] = set()
    for k, onset in enumerate(onsets):
        end = min(onset + horizon, onsets[k + 1] if k + 1 < len(onsets) else stop)
        hits = [s for s in samples if onset <= s < end]
        explained.update(hits)
        if hits:
            delays.append(hits[0] - onset)
    false = len([s for s in samples if s not in explained])
    return {
        "onsets": len(onsets),
        "detected": len(delays),
        "missed": len(onsets) - len(delays),
        "mean_delay": float(np.mean(delays)) if delays else None,
        "false_alarms": false,
        "false_alarms_per_10k": round(1e4 * false / max(stop - start, 1), 3),
    }


def recovery(y, p, onset: int, window: int = 2_500, step: int = 250, level: float = 0.8) -> dict[str, Any]:
    """Transactions until rolling PR-AUC regains ``level`` of its value before the onset."""
    ends, values = rolling_pr_auc(y, p, window, step)
    before = values[ends <= onset]
    if len(before) == 0:
        return {"baseline": None, "trough": None, "recovery": None, "recovered": False}
    base = float(np.nanmean(before))
    after, at = values[ends > onset], ends[ends > onset]
    if len(after) == 0:
        return {"baseline": base, "trough": None, "recovery": None, "recovered": False}
    k = int(np.nanargmin(after))
    back = np.flatnonzero(after[k:] >= level * base)
    degraded = bool(after[k] < level * base)
    return {
        "baseline": round(base, 4),
        "trough": round(float(after[k]), 4),
        "degraded": degraded,
        "recovered": bool(len(back)) if degraded else True,
        "recovery": int(at[k + back[0]] - onset) if degraded and len(back) else None,
    }
