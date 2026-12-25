"""When to retrain, how to train a challenger, and when it may replace the champion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from sentinel.evaluation.metrics import pr_auc
from sentinel.models.batch.xgb import BatchModel, train_batch_model
from sentinel.risk.decision import CostModel


@dataclass(frozen=True)
class PromotionCriteria:
    """A challenger must satisfy *all* of these on a holdout neither model has trained on."""

    min_holdout_frauds: int = 12
    min_pr_auc_gain: float = 0.02
    max_cost_ratio: float = 1.05
    """Challenger cost divided by champion cost on the same holdout."""


@dataclass(frozen=True)
class RetrainConfig:
    window: int = 12_000
    min_labels: int = 1_500
    min_frauds: int = 40
    holdout_frauds: int = 30
    """The holdout is the newest suffix with this many frauds (10-30% of the window)."""
    cooldown_labels: int = 800
    recency_half_life: int = 1_500
    """Weight decay used for drift-triggered training only; schedules use the full window."""
    params: dict[str, Any] | None = None


@dataclass
class ChallengeResult:
    accepted: bool
    reasons: list[str]
    metrics: dict[str, float]
    model: BatchModel | None
    trained_on: int = 0
    holdout: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self) if self.model is None else {**self.__dict__}
        d.pop("model")
        return d


def judge(champion: BatchModel, challenger: BatchModel, X, y, amount, criteria: PromotionCriteria, cost: CostModel) -> ChallengeResult:  # fmt: skip
    """Compare two fitted models on one chronological holdout."""
    pc, pn = champion.predict(X), challenger.predict(X)
    cost_c = cost.breakdown(y, amount, champion.policy.decide(pc))["total_cost"]
    cost_n = cost.breakdown(y, amount, challenger.policy.decide(pn))["total_cost"]
    m = {
        "champion_pr_auc": pr_auc(y, pc),
        "challenger_pr_auc": pr_auc(y, pn),
        "champion_cost": cost_c,
        "challenger_cost": cost_n,
        "holdout_frauds": float(np.sum(y)),
    }
    reasons = []
    if np.sum(y) < criteria.min_holdout_frauds:
        reasons.append(f"holdout has {int(np.sum(y))} frauds; {criteria.min_holdout_frauds} needed")
    elif m["challenger_pr_auc"] < m["champion_pr_auc"] + criteria.min_pr_auc_gain:
        reasons.append("PR-AUC gain is below the required margin")
    if cost_n > criteria.max_cost_ratio * cost_c:
        reasons.append("expected cost is higher than the champion's")
    accepted = not reasons
    return ChallengeResult(
        accepted, reasons or ["all promotion criteria satisfied"],
        {k: round(float(v), 4) for k, v in m.items()}, challenger,
    )  # fmt: skip


def holdout_start(y, frauds: int) -> int:
    """Index where the newest suffix holding ``frauds`` positives begins, within 10-30%."""
    y = np.asarray(y)
    from_end = np.cumsum(y[::-1])
    size = int(np.searchsorted(from_end, frauds)) + 1
    return len(y) - int(np.clip(size, 0.10 * len(y), 0.30 * len(y)))


def challenge(
    champion: BatchModel,
    X,
    y,
    amount,
    *,
    cfg: RetrainConfig,
    criteria: PromotionCriteria,
    cost: CostModel,
    version: str,
    seed: int = 0,
    drifted: bool = True,
    **train_options: Any,
) -> ChallengeResult:
    """Train on the older share of a labelled, time-ordered window and judge on the newest."""
    X, y, amount = np.asarray(X), np.asarray(y), np.asarray(amount)
    cut = holdout_start(y, cfg.holdout_frauds)
    if len(y) < cfg.min_labels or y[:cut].sum() < cfg.min_frauds:
        why = f"only {len(y)} labels and {int(y.sum())} frauds available"
        return ChallengeResult(False, [why], {}, None)
    weight = 0.5 ** (np.arange(cut)[::-1] / cfg.recency_half_life) if drifted else None
    challenger = train_batch_model(
        X[:cut], y[:cut], amount[:cut], params=cfg.params, cost=cost, weight=weight,
        seed=seed, version=version, tail=0.2, **train_options,
    )  # fmt: skip
    result = judge(champion, challenger, X[cut:], y[cut:], amount[cut:], criteria, cost)
    result.trained_on, result.holdout = cut, len(y) - cut
    return result
