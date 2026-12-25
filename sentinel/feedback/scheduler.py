"""Delayed, randomly arriving and occasionally corrected fraud labels."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

HOUR = 3_600.0


@dataclass(frozen=True)
class LabelDelay:
    """Delay model in hours of stream time. ``mean_hours = 0`` means immediate labels."""

    mean_hours: float = 0.0
    randomised: bool = True
    correction_rate: float = 0.0
    """Share of frauds first reported as legitimate and corrected later. Legitimate rows are
    wrongly disputed 50 times less often, so both kinds of error are about equally common."""

    def arrival_times(self, timestamps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.mean_hours <= 0:
            return timestamps.astype(float).copy()
        mean = self.mean_hours * HOUR
        n = len(timestamps)
        delay = mean * (0.25 + 0.75 * rng.exponential(1.0, n)) if self.randomised else mean
        return timestamps + delay


@dataclass(frozen=True, order=True)
class LabelEvent:
    arrival: float
    index: int
    label: int
    kind: str = "verified"  # verified | review | correction


class FeedbackScheduler:
    """Priority queue of label events, plus the bookkeeping that makes feedback idempotent."""

    def __init__(self, delay: LabelDelay, seed: int = 0, review_hours: float | None = None):
        self.delay = delay
        self.review_hours = review_hours
        self._rng = np.random.default_rng(seed)
        self._queue: list[LabelEvent] = []
        self._applied: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._queue)

    def submit(self, index: int, timestamp: float, label: int, reviewed: bool = False) -> None:
        """Schedule the ground truth for a transaction that has just been scored."""
        arrival = float(self.delay.arrival_times(np.array([timestamp]), self._rng)[0])
        kind = "verified"
        if reviewed and self.review_hours is not None:
            arrival, kind = min(arrival, timestamp + self.review_hours * HOUR), "review"
        wrong = self.delay.correction_rate * (1.0 if label else 0.02)
        if wrong and self._rng.random() < wrong:
            heapq.heappush(self._queue, LabelEvent(arrival, index, 1 - label, kind))
            later = arrival + max(self.delay.mean_hours, 1.0) * HOUR
            heapq.heappush(self._queue, LabelEvent(later, index, label, "correction"))
        else:
            heapq.heappush(self._queue, LabelEvent(arrival, index, label, kind))

    def due(self, now: float) -> list[LabelEvent]:
        out = []
        while self._queue and self._queue[0].arrival <= now:
            out.append(heapq.heappop(self._queue))
        return out

    def apply(self, event: LabelEvent) -> str:
        """Classify an event as ``new``, ``corrected`` or ``duplicate``. Safe to repeat.

        Models learn from ``new`` events only: a tree cannot unlearn, so corrections update
        metrics and the retraining buffer but never trigger a second incremental update.
        """
        previous = self._applied.get(event.index)
        if previous is None:
            self._applied[event.index] = event.label
            return "new"
        if previous == event.label or event.kind != "correction":
            return "duplicate"
        self._applied[event.index] = event.label
        return "corrected"
