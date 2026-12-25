"""Learning strategies compared in the experiments and used by the live simulation.

Every strategy sees the same features and learns only from labels that have arrived. The
runner calls ``predict`` for a transaction strictly before ``learn`` can see its label.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sentinel.drift.monitor import DetectorConfig, DriftEvent, DriftMonitor
from sentinel.models.batch.xgb import BatchModel, train_batch_model
from sentinel.models.calibration.calibrators import PlattCalibrator, logit, sigmoid
from sentinel.models.online.river_models import OnlineModel
from sentinel.retraining.champion import (
    ChallengeResult,
    PromotionCriteria,
    RetrainConfig,
    challenge,
    holdout_start,
)
from sentinel.risk.decision import CostModel, Policy, optimise_policy


@dataclass
class Batch:
    """Labelled feedback in arrival order. ``p`` is the score given at prediction time."""

    X: np.ndarray
    y: np.ndarray
    amount: np.ndarray
    ts: np.ndarray
    p: np.ndarray
    now: float = 0.0
    sample: int = 0
    raw: np.ndarray | None = None
    """Scores before final calibration, for strategies that recalibrate themselves."""


PRIOR_ODDS = 49.0
"""Reference odds of a legitimate transaction (2% fraud), used only to weight blend members."""


def balanced_loss(p, y) -> np.ndarray:
    """Log loss as if both classes were equally common.

    Rare-class scores must be moved to the balanced scale first. Otherwise a well-calibrated
    model that says 30% loses to an overconfident one that says 90%.
    """
    z = logit(p) + np.log(PRIOR_ODDS)
    q = np.clip(sigmoid(z), 1e-4, 1 - 1e-4)
    y = np.asarray(y)
    return np.where(y == 1, -np.log(q), -np.log(1 - q) / PRIOR_ODDS)


class Strategy:
    name = "strategy"

    def __init__(self) -> None:
        self.policy = Policy()
        self.log: list[dict[str, Any]] = []
        self.last_raw: np.ndarray | None = None

    def warm_start(self, b: Batch) -> None: ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def learn(self, b: Batch) -> None: ...

    def observe(self, X: np.ndarray, p: np.ndarray, ts: np.ndarray, first: int) -> None:
        """Unlabelled monitoring hook, called right after scoring."""

    @property
    def version(self) -> str:
        return self.name


class StaticStrategy(Strategy):
    """A frozen model: anything with ``predict(X)`` and a policy."""

    def __init__(self, name: str, model: Any, policy: Policy):
        super().__init__()
        self.name, self.model, self.policy = name, model, policy

    def predict(self, X):
        return self.model.predict(X)

    @property
    def version(self) -> str:
        return getattr(self.model, "version", self.name)


class History:
    """Bounded buffer of labelled rows, ordered by transaction time when read."""

    def __init__(self, size: int):
        self.rows: deque[tuple] = deque(maxlen=size)
        self.total = 0

    def extend(self, b: Batch) -> None:
        self.rows.extend(zip(b.ts, b.X, b.y, b.amount, b.p, strict=True))
        self.total += len(b.y)

    def arrays(self, last: int | None = None):
        rows = list(self.rows)[-last:] if last else list(self.rows)
        rows.sort(key=lambda r: r[0])
        ts, X, y, amount, p = zip(*rows, strict=True)
        return np.array(ts), np.stack(X), np.array(y), np.array(amount), np.array(p)


class PeriodicRetrainStrategy(Strategy):
    """Refit on a sliding window every ``every`` labels; deployed without a comparison."""

    def __init__(self, name: str = "periodic_xgb", every: int = 4_000, window: int = 12_000,
                 params: dict | None = None, cost: CostModel | None = None, seed: int = 0):  # fmt: skip
        super().__init__()
        self.name, self.every, self.params, self.seed = name, every, params, seed
        self.cost = cost or CostModel()
        self.history = History(window)
        self.model: BatchModel | None = None
        self._next = 0
        self.retrains = 0

    def warm_start(self, b: Batch) -> None:
        self.history.extend(b)
        self._fit()
        self._next = self.history.total + self.every

    def _fit(self) -> None:
        _, X, y, amount, _ = self.history.arrays()
        try:
            self.model = train_batch_model(X, y, amount, params=self.params, cost=self.cost,
                                           seed=self.seed, version=f"periodic-r{self.retrains}")  # fmt: skip
        except ValueError:
            return
        self.policy = self.model.policy

    def predict(self, X):
        return self.model.predict(X)

    def learn(self, b: Batch) -> None:
        self.history.extend(b)
        if self.history.total >= self._next:
            self._next = self.history.total + self.every
            self.retrains += 1
            self._fit()
            self.log.append({"type": "retrain", "sample": b.sample, "ts": b.now})


class OnlineStrategy(Strategy):
    """Pure incremental learning; thresholds follow the strategy's own recent scores."""

    def __init__(self, name: str, kind: str, seed: int = 0, cost: CostModel | None = None,
                 neg_keep: float = 0.2, retune_every: int = 1_000, window: int = 5_000, **options: Any):  # fmt: skip
        super().__init__()
        self.name = name
        self.model = OnlineModel(kind, seed=seed, neg_keep=neg_keep, **options)
        self.cost = cost or CostModel()
        self.recent = History(window)
        self.retune_every = retune_every
        self._next = 0

    @property
    def version(self) -> str:
        return self.model.version

    def warm_start(self, b: Batch) -> None:
        # Prequential even here, so the thresholds are tuned on out-of-sample scores.
        p = np.empty(len(b.y))
        for i, (x, y) in enumerate(zip(b.X, b.y, strict=True)):
            p[i] = self.model.predict_one(x)
            self.model.learn_one(x, y)
        self.recent.extend(Batch(b.X, b.y, b.amount, b.ts, p))
        self._retune()

    def _retune(self) -> None:
        _, _, y, amount, p = self.recent.arrays()
        self.policy = optimise_policy(y, p, amount, self.cost)
        self._next = self.recent.total + self.retune_every

    def predict(self, X):
        return self.model.predict(X)

    def learn(self, b: Batch) -> None:
        for x, y in zip(b.X, b.y, strict=True):
            self.model.learn_one(x, y)
        self.recent.extend(b)
        if self.recent.total >= self._next:
            self._retune()


@dataclass(frozen=True)
class HybridOptions:
    """Component switches, which double as the ablation study."""

    online: bool = True
    detect: bool = True
    retrain: bool = True
    imbalance: bool = True
    adapt_threshold: bool = True
    calibrate: bool = True
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    retraining: RetrainConfig = field(default_factory=RetrainConfig)
    criteria: PromotionCriteria = field(default_factory=PromotionCriteria)
    schedule: int | None = 8_000
    """Fallback retraining interval in labels when no drift is reported."""
    members: tuple[str, ...] = ("arf", "logistic")
    blend_half_life: float = 30.0
    """Memory of the blend weights, in class-balanced label units."""


class HybridStrategy(Strategy):
    """SentiNel: XGBoost champion + online forest + drift-triggered champion-challenger loop."""

    def __init__(self, champion: BatchModel | None = None, options: HybridOptions | None = None,
                 cost: CostModel | None = None, seed: int = 0, name: str = "sentinel_hybrid",
                 unlabelled_monitoring: bool = True, online_options: dict | None = None):  # fmt: skip
        super().__init__()
        self.name, self.seed = name, seed
        self.opt = options or HybridOptions()
        self.cost = cost or CostModel()
        self.champion: Any = champion  # set at construction or by warm_start
        self.previous: BatchModel | None = None
        keep = 0.2 if self.opt.imbalance else 1.0
        self.online = [
            OnlineModel(kind, seed=seed, neg_keep=keep, **(online_options or {}))
            for kind in (self.opt.members if self.opt.online else ())
        ]
        self.history = History(self.opt.retraining.window)
        self.monitor = DriftMonitor(self.opt.detector, unlabelled=unlabelled_monitoring)
        self.calibrator = PlattCalibrator()
        self._loss = np.zeros(1 + len(self.online))
        self._mass = np.full(1 + len(self.online), 1e-9)
        self._next_tune = 0
        self._last_retrain = 0
        self._stages: list[int] = []
        self.retrains = self.promotions = self.rejections = 0
        self.challenges: list[tuple[dict[str, Any], ChallengeResult]] = []

    # -- prediction ------------------------------------------------------------------------
    @property
    def version(self) -> str:
        return self.champion.version if self.champion else self.name

    @property
    def weights(self) -> np.ndarray:
        """Champion first, then the online members: softmax of recent class-balanced log loss."""
        z = -10.0 * (self._loss / self._mass)
        w = np.exp(z - z.max())
        w = np.maximum(w / w.sum(), 0.03)
        return w / w.sum()

    @property
    def online_weight(self) -> float:
        return float(1 - self.weights[0])

    def components(self, X) -> np.ndarray:
        """Score matrix with one row per member."""
        return np.stack([self.champion.predict(X), *(m.predict(X) for m in self.online)])

    def blend(self, scores: np.ndarray) -> np.ndarray:
        return sigmoid(self.weights @ logit(scores)) if self.online else scores[0]

    def calibrated(self, raw) -> np.ndarray:
        return self.calibrator.transform(raw) if self.opt.calibrate else raw

    def predict(self, X):
        self.last_raw = self.blend(self.components(X))
        return self.calibrated(self.last_raw)

    # -- learning --------------------------------------------------------------------------
    def warm_start(self, b: Batch) -> None:
        if self.champion is None:
            self.champion = train_batch_model(
                b.X, b.y, b.amount, params=self.opt.retraining.params, cost=self.cost,
                seed=self.seed, version="champion-0", class_weighting=self.opt.imbalance,
                calibrate=self.opt.calibrate,
            )  # fmt: skip
        self.monitor.model_version = self.champion.version
        self.policy = self.champion.policy
        n = len(b.y)
        # The champion's scores on its own training rows are optimistic, so the blend starts
        # from the newest quarter only, which the booster was not fitted on.
        tail = int(n * 0.75)
        champion = self.champion.predict(b.X)
        raw = np.full(n, np.nan)
        for i, (x, y) in enumerate(zip(b.X, b.y, strict=True)):
            if i >= tail:
                row = np.array([champion[i], *(m.predict_one(x) for m in self.online)])
                raw[i] = self.blend(row[:, None])[0]
                self._update_blend(row, y)
            for m in self.online:
                m.learn_one(x, y)
        self.monitor.seed_prevalence(b.y)
        self.monitor.seed(b.y[tail:], champion[tail:], self.policy.review_threshold)
        self.history.extend(Batch(b.X, b.y, b.amount, b.ts, raw))
        self._last_retrain = self.history.total
        self._next_tune = self.history.total + 1_000

    def _update_blend(self, scores: np.ndarray, y: int) -> None:
        mass = 1.0 if y else 1 / PRIOR_ODDS
        decay = 0.5 ** (mass / self.opt.blend_half_life)
        self._loss = decay * self._loss + balanced_loss(scores, y)
        self._mass = decay * self._mass + mass

    def observe(self, X, p, ts, first) -> None:
        if self.opt.detect and self.monitor.unlabelled:
            for i in range(len(p)):
                self.monitor.observe_prediction(X[i], float(p[i]), float(ts[i]), first + i)

    def learn(self, b: Batch) -> None:
        scores = self.components(b.X)
        threshold = self.champion.policy.review_threshold
        events: list[DriftEvent] = []
        for i, (x, y) in enumerate(zip(b.X, b.y, strict=True)):
            self._update_blend(scores[:, i], y)
            for m in self.online:
                m.learn_one(x, y)
            if self.opt.detect:
                events += self.monitor.observe_label(int(y), float(scores[0, i]), threshold, b.now, b.sample)
        raw = b.p if b.raw is None else b.raw
        self.history.extend(Batch(b.X, b.y, b.amount, b.ts, raw))
        self._schedule(events)
        self._maybe_retrain(b)
        if self.history.total >= self._next_tune:
            self._next_tune = self.history.total + 1_000
            self._retune()

    def _schedule(self, events: list[DriftEvent]) -> None:
        if not self.opt.retrain:
            return
        now = self.history.total
        for e in events:
            if e.kind in ("suspected_concept_drift", "performance_degradation"):
                # Few labels describe the new concept at first, so try again as they accrue.
                self._stages = [now, now + 1_000, now + 2_500, now + 5_000]
                e.action = "retraining_requested"

    def _maybe_retrain(self, b: Batch) -> None:
        if not self.opt.retrain:
            return
        now, cfg = self.history.total, self.opt.retraining
        trigger = None
        if self._stages and now >= self._stages[0]:
            trigger = "drift"
        elif self.opt.schedule and now - self._last_retrain >= self.opt.schedule:
            trigger = "schedule"
        if trigger is None or now - self._last_retrain < cfg.cooldown_labels:
            return
        self._stages = [s for s in self._stages if s > now]
        self._last_retrain = now
        self.retrains += 1
        _ts, X, y, amount, _ = self.history.arrays()
        result = challenge(
            self.champion, X, y, amount, cfg=cfg, criteria=self.opt.criteria, cost=self.cost,
            version=f"challenger-{self.retrains}", seed=self.seed + self.retrains,
            drifted=trigger == "drift", class_weighting=self.opt.imbalance, calibrate=self.opt.calibrate,
        )  # fmt: skip
        entry = {"type": "challenge", "trigger": trigger, "sample": b.sample, "ts": b.now,
                 "champion": self.champion.version, "challenger": f"challenger-{self.retrains}",
                 **result.to_dict()}  # fmt: skip
        self.log.append(entry)
        self.challenges.append((entry, result))
        if result.accepted and result.model is not None:
            self._promote(result.model, X, y)
        else:
            self.rejections += 1

    def _promote(self, model: BatchModel, X, y) -> None:
        self.previous, self.champion = self.champion, model
        self.promotions += 1
        self.monitor.model_changed(model.version)
        # Restart the champion's loss and drift reference from the unseen holdout.
        cut = holdout_start(y, self.opt.retraining.holdout_frauds)
        p, t = model.predict(X[cut:]), np.asarray(y[cut:])
        self.monitor.seed(t, p, model.policy.review_threshold)
        mass = np.where(t == 1, 1.0, 1 / PRIOR_ODDS).sum()
        self._loss[0] = self._mass[0] * balanced_loss(p, t).sum() / mass
        self._retune()

    def _retune(self) -> None:
        """Refresh the final calibration and thresholds on the newest labelled scores."""
        _, _, y, amount, raw = self.history.arrays(4_000)
        known = np.isfinite(raw)  # rows used to fit the first champion have no honest score
        y, amount, raw = y[known], amount[known], raw[known]
        if y.sum() < 15:
            return
        if self.opt.calibrate:
            self.calibrator = PlattCalibrator().fit(raw, y)
        if self.opt.adapt_threshold:
            self.policy = optimise_policy(y, self.calibrated(raw), amount, self.cost)
