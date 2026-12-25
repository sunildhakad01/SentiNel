"""Risk scores, the approve/review/block policy and the simulated financial cost model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

APPROVE, REVIEW, BLOCK = 0, 1, 2
DECISIONS = ("approve", "review", "block")


@dataclass(frozen=True)
class CostModel:
    """Illustrative unit economics. Every amount is a simulated estimate, not real money."""

    recovery_rate: float = 0.20
    chargeback_fee: float = 15.0
    decline_margin: float = 0.03
    decline_friction: float = 12.0
    review_cost: float = 4.0
    review_detection: float = 0.90
    review_capacity: float = 0.03
    """Maximum share of transactions that analysts can review."""

    def breakdown(self, y, amount, decision) -> dict[str, float]:
        y = np.asarray(y).astype(bool)
        amount, d = np.asarray(amount, float), np.asarray(decision)
        loss = amount * (1 - self.recovery_rate) + self.chargeback_fee
        missed = loss[y & (d == APPROVE)].sum()
        slipped = (1 - self.review_detection) * loss[y & (d == REVIEW)].sum()
        declined = ~y & (d == BLOCK)
        decline = (self.decline_margin * amount[declined] + self.decline_friction).sum()
        review = self.review_cost * (d == REVIEW).sum()
        return {
            "fraud_loss": float(missed + slipped),
            "false_decline_cost": float(decline),
            "review_cost": float(review),
            "total_cost": float(missed + slipped + decline + review),
        }

    def do_nothing(self, y, amount) -> float:
        return self.breakdown(y, amount, np.zeros(len(y), int))["total_cost"]


@dataclass(frozen=True)
class Policy:
    review_threshold: float = 0.10
    block_threshold: float = 0.60

    def __post_init__(self) -> None:
        if not 0 <= self.review_threshold <= self.block_threshold <= 1.0001:
            raise ValueError("expected 0 <= review_threshold <= block_threshold <= 1")

    def decide(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.where(p >= self.block_threshold, BLOCK, np.where(p >= self.review_threshold, REVIEW, APPROVE))  # fmt: skip

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def risk_score(p) -> np.ndarray:
    """Calibrated probability to a 0-100 score on a log-odds scale.

    A linear mapping would crowd nearly every transaction into 0-5, because fraud is rare.
    The mapping is monotone, so it never changes how transactions rank.
    """
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-3)
    lo, hi = np.log(1e-4 / (1 - 1e-4)), np.log((1 - 1e-3) / 1e-3)
    return np.round(100 * ((np.log(p / (1 - p)) - lo) / (hi - lo)), 1)


def optimise_policy(y, p, amount, cost: CostModel, grid: int = 24) -> Policy:
    """Grid-search the two thresholds on *past* labelled data, within review capacity."""
    y, p, amount = np.asarray(y).astype(bool), np.asarray(p, float), np.asarray(amount, float)
    if y.sum() < 5:
        return Policy()
    order = np.argsort(-p, kind="mergesort")
    y, p, amount = y[order], p[order], amount[order]
    n = len(y)
    loss = np.where(y, amount * (1 - cost.recovery_rate) + cost.chargeback_fee, 0.0)
    decline = np.where(y, 0.0, cost.decline_margin * amount + cost.decline_friction)
    c_loss, c_decline = np.r_[0, np.cumsum(loss)], np.r_[0, np.cumsum(decline)]
    # Candidate cut positions: denser near the top of the ranking, where decisions happen.
    cuts = np.unique(np.r_[0, np.geomspace(1, max(2, 0.2 * n), grid * 2).astype(int)])
    best = (np.inf, 0, 0)
    for b in cuts:
        for r in cuts[cuts >= b]:
            reviewed = r - b
            if reviewed > cost.review_capacity * n:
                break
            total = (
                c_decline[b]
                + cost.review_cost * reviewed
                + (1 - cost.review_detection) * (c_loss[r] - c_loss[b])
                + c_loss[-1] - c_loss[r]
            )  # fmt: skip
            if total < best[0]:
                best = (total, b, r)
    _, b, r = best

    def cut(i: int) -> float:
        if i == 0:
            return 1.0
        return float(p[i - 1] if i >= n else (p[i - 1] + p[i]) / 2)

    return Policy(min(cut(r), cut(b)), cut(b))
