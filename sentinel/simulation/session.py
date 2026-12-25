"""One visitor's bounded, isolated simulation.

This class is the single implementation behind the API's Simulation Lab and the in-browser
engine. A frozen champion and an adaptive strategy score the same stream; labels arrive late;
drift monitoring, challenger training and promotion happen for real, inside the session only.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from sentinel.drift.monitor import DetectorConfig
from sentinel.evaluation.drift_eval import detection_quality
from sentinel.evaluation.metrics import pr_auc
from sentinel.explainability.explain import explain_batch, explain_by_occlusion
from sentinel.features.engine import FeatureEngine
from sentinel.feedback.scheduler import FeedbackScheduler, LabelDelay
from sentinel.inference.strategies import (
    Batch,
    HybridOptions,
    HybridStrategy,
    OnlineStrategy,
    StaticStrategy,
    Strategy,
)
from sentinel.models.batch.xgb import BatchModel
from sentinel.retraining.champion import RetrainConfig
from sentinel.risk.decision import DECISIONS, REVIEW, CostModel, risk_score
from sentinel.simulation.generator import (
    CATEGORIES,
    GroundTruth,
    StreamConfig,
    TransactionStream,
    generate_stream,
)

MAX_TRANSACTIONS = 30_000
WARMUP = 4_000
STRATEGIES = ("hybrid", "online_forest", "retrain_only")
_RECENT = 400


@dataclass(frozen=True)
class SessionConfig:
    n_transactions: int = 15_000
    """Transactions scored live, after the warm-up."""
    scenario: str = "sudden"
    onset: float = 0.4
    intensity: float = 0.8
    fraud_rate: float = 0.02
    label_delay_hours: float = 6.0
    correction_rate: float = 0.05
    strategy: str = "hybrid"
    sensitivity: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not 2_000 <= self.n_transactions <= MAX_TRANSACTIONS:
            raise ValueError(f"n_transactions must be between 2,000 and {MAX_TRANSACTIONS:,}")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not 0 <= self.label_delay_hours <= 72:
            raise ValueError("label_delay_hours must be between 0 and 72")
        if not 0.1 <= self.onset <= 0.9 or not 0.25 <= self.sensitivity <= 4:
            raise ValueError("onset must be in [0.1, 0.9] and sensitivity in [0.25, 4]")


class SimulationSession:
    def __init__(self, cfg: SessionConfig, champion: BatchModel):
        self.cfg, self.cost = cfg, CostModel()
        total = WARMUP + cfg.n_transactions
        self.stream_config = StreamConfig(
            total, seed=cfg.seed, scenario=cfg.scenario, intensity=cfg.intensity, fraud_rate=cfg.fraud_rate,
            onset=(WARMUP + cfg.onset * cfg.n_transactions) / total,
            width=0.3 * cfg.n_transactions / total, period=0.2 * cfg.n_transactions / total,
        )  # fmt: skip
        self.stream = generate_stream(self.stream_config)
        self.engine = FeatureEngine()
        self.static = StaticStrategy("static", champion, champion.policy)
        self.adaptive = self._build(champion)
        self.feedback = FeedbackScheduler(
            LabelDelay(cfg.label_delay_hours, correction_rate=cfg.correction_rate), cfg.seed, review_hours=1.0
        )
        self.X = np.zeros((total, 20), np.float32)
        self.p = np.full((2, total), np.nan)
        self.raw = np.full(total, np.nan)
        self.decision = np.zeros((2, total), np.int8)
        self.label = np.full(total, -1, np.int8)
        self.versions: list[str] = []
        self.cursor = WARMUP
        self.series: list[dict[str, Any]] = []
        self.revision = 0
        self.recent: deque[int] = deque(maxlen=_RECENT)
        self.latency_us: deque[float] = deque(maxlen=200)
        self.counts = {"labels": 0, "corrected": 0, "duplicates": 0, "reviews": 0}
        self.scenario = cfg.scenario
        self.injections: list[dict[str, Any]] = []
        self._warm_up()

    def _build(self, champion: BatchModel) -> Strategy:
        if self.cfg.strategy == "online_forest":
            return OnlineStrategy("online_forest", "arf", seed=self.cfg.seed, n_models=10)
        options = HybridOptions(
            online=self.cfg.strategy == "hybrid",
            detector=DetectorConfig(sensitivity=self.cfg.sensitivity),
            retraining=RetrainConfig(window=8_000),
        )
        return HybridStrategy(champion, options, seed=self.cfg.seed, name=self.cfg.strategy)

    def _warm_up(self) -> None:
        """Build customer history and prime the online models on fully labelled data."""
        c, y = self.stream.columns, self.stream.labels
        for i in range(WARMUP):
            tx = self.stream.record(i)
            self.X[i] = self.engine.process(tx)
            self.engine.observe_label(tx["merchant_id"], int(y[i]))
        s = slice(0, WARMUP)
        self.adaptive.warm_start(
            Batch(self.X[s], y[s], c["amount"][s], c["timestamp"][s], np.full(WARMUP, np.nan))
        )

    @property
    def total(self) -> int:
        return len(self.stream)

    @property
    def finished(self) -> bool:
        return self.cursor >= self.total

    def step(self, n: int = 50) -> int:
        """Score up to ``n`` transactions, then apply the labels that have arrived."""
        lo, hi = self.cursor, min(self.cursor + n, self.total)
        if lo >= hi:
            return 0
        ts = self.stream.columns["timestamp"]
        t0 = time.perf_counter()
        for i in range(lo, hi):
            self.X[i] = self.engine.process(self.stream.record(i))
        X = self.X[lo:hi]
        for k, strategy in enumerate((self.static, self.adaptive)):
            p = strategy.predict(X)
            self.p[k, lo:hi] = p
            self.decision[k, lo:hi] = strategy.policy.decide(p)
        self.raw[lo:hi] = self.p[1, lo:hi] if self.adaptive.last_raw is None else self.adaptive.last_raw
        self.latency_us.append((time.perf_counter() - t0) * 1e6 / (hi - lo))
        self.versions += [self.adaptive.version] * (hi - lo)
        self.adaptive.observe(X, self.p[1, lo:hi], ts[lo:hi], lo)
        self.cursor = hi
        for i in range(lo, hi):
            self.recent.append(i)
            reviewed = self.decision[1, i] == REVIEW
            self.counts["reviews"] += int(reviewed)
            self.feedback.submit(i, float(ts[i]), int(self.stream.labels[i]), bool(reviewed))
        self._apply_feedback(float(ts[hi - 1]))
        if (hi - WARMUP) // 250 > (lo - WARMUP) // 250 or self.finished:
            self.series.append(self._point())
        self.revision += 1
        return hi - lo

    def _apply_feedback(self, now: float) -> None:
        learn = []
        for event in self.feedback.due(now):
            i, outcome = event.index, self.feedback.apply(event)
            merchant = f"M{int(self.stream.columns['merchant'][i]):04d}"
            if outcome == "duplicate":
                self.counts["duplicates"] += 1
                continue
            previous = None if outcome == "new" else int(self.label[i])
            self.engine.observe_label(merchant, event.label, previous)
            self.label[i] = event.label
            if outcome == "new":
                learn.append(i)
                self.counts["labels"] += 1
            else:
                self.counts["corrected"] += 1
        if learn:
            idx = np.array(learn)
            c = self.stream.columns
            self.adaptive.learn(Batch(
                self.X[idx], self.label[idx].astype(int), c["amount"][idx], c["timestamp"][idx],
                self.p[1, idx], now, self.cursor, self.raw[idx],
            ))  # fmt: skip

    def inject_drift(self, scenario: str, intensity: float = 0.8) -> int:
        """Replace the unseen remainder of the stream with one that drifts from now on.

        The population is drawn first from the same seed, so customers and merchants stay the
        same people. Everything that has already been scored is left untouched.
        """
        remaining = self.total - self.cursor
        if remaining < 1_000:
            raise ValueError("fewer than 1,000 transactions remain; start a new simulation")
        now = self.stream.columns["timestamp"][self.cursor - 1]
        base = self.stream_config
        cfg = replace(
            base, scenario=scenario, intensity=intensity, onset=self.cursor / base.n_transactions,
            width=0.5 * remaining / base.n_transactions, period=0.35 * remaining / base.n_transactions,
        )  # fmt: skip
        fresh = generate_stream(cfg)
        k = int(np.searchsorted(fresh.columns["timestamp"], now, side="right"))
        take = min(remaining, len(fresh) - k)
        old, i = self.stream, self.cursor
        columns = {
            c: np.concatenate([old.columns[c][:i], fresh.columns[c][k : k + take]]) for c in old.columns
        }
        truth = GroundTruth(scenario, [*(t for t in old.truth.onset_times if t < now)])
        truth.onset_indices = [j for j in old.truth.onset_indices if j < i]
        if scenario != "none" and intensity > 0:
            later = [j - k + i for j in fresh.truth.onset_indices[1:] if j - k < take]
            truth.onset_indices += [i, *later]
            truth.onset_times += [float(now), *fresh.truth.onset_times[1 : 1 + len(later)]]
        labels = np.concatenate([old.labels[:i], fresh.labels[k : k + take]])
        self.stream = TransactionStream(cfg, columns, labels, truth)
        self.scenario = scenario
        self.injections.append({"n": i - WARMUP, "scenario": scenario, "intensity": intensity})
        return i - WARMUP

    # -- reporting -------------------------------------------------------------------------
    def _labelled(self, last: int | None = None) -> np.ndarray:
        idx = WARMUP + np.flatnonzero(self.label[WARMUP : self.cursor] >= 0)
        return idx[-last:] if last else idx

    def _performance(self, k: int, idx: np.ndarray) -> dict[str, float | None]:
        y, p = self.label[idx].astype(int), self.p[k, idx]
        d = self.decision[k, idx]
        flagged = d > 0
        frauds = int(y.sum())
        return {
            "pr_auc": _num(pr_auc(y, p)) if frauds >= 5 else None,
            "recall": _num(flagged[y == 1].mean()) if frauds else None,
            "precision": _num(y[flagged].mean()) if flagged.any() else None,
            "false_positive_rate": _num(flagged[y == 0].mean(), 5) if (y == 0).any() else None,
            **{
                n: _num(v, 1)
                for n, v in self.cost.breakdown(y, self.stream.columns["amount"][idx], d).items()
            },
        }

    def _point(self) -> dict[str, Any]:
        window, everything = self._labelled(2_000), self._labelled()
        s, a = self._performance(0, window), self._performance(1, window)
        y, amount = self.label[everything].astype(int), self.stream.columns["amount"][everything]
        cost = [self.cost.breakdown(y, amount, self.decision[k, everything])["total_cost"] for k in (0, 1)]
        recent = slice(max(WARMUP, self.cursor - 1_000), self.cursor)
        return {
            "n": self.cursor - WARMUP,
            "ts": float(self.stream.columns["timestamp"][self.cursor - 1]),
            "static_pr_auc": s["pr_auc"], "adaptive_pr_auc": a["pr_auc"],
            "static_recall": s["recall"], "adaptive_recall": a["recall"],
            "static_cost": round(cost[0], 1), "adaptive_cost": round(cost[1], 1),
            "mean_score": _num(self.p[1, recent].mean(), 5),
            "flag_rate": _num((self.decision[1, recent] > 0).mean(), 5),
            "online_weight": _num(getattr(self.adaptive, "online_weight", 1.0)),
        }  # fmt: skip

    def transaction(self, i: int) -> dict[str, Any]:
        tx = self.stream.record(i)
        return {
            **tx,
            "index": i,
            "fraud_probability": _num(self.p[1, i], 5),
            "static_probability": _num(self.p[0, i], 5),
            "risk_score": float(risk_score(self.p[1, i])),
            "decision": DECISIONS[int(self.decision[1, i])],
            "static_decision": DECISIONS[int(self.decision[0, i])],
            "model_version": self.versions[i - WARMUP],
            "feedback": {-1: "pending", 0: "legitimate", 1: "fraud"}[int(self.label[i])],
        }

    def explain(self, index: int) -> dict[str, Any]:
        """TreeSHAP for the current champion and occlusion for the served adaptive score."""
        if not WARMUP <= index < self.cursor:
            raise IndexError("transaction has not been scored in this session")
        x = self.X[index]
        champion = getattr(self.adaptive, "champion", None) or self.static.model
        reference = np.median(self.X[:WARMUP], axis=0)
        return {
            "transaction": self.transaction(index),
            "champion": explain_batch(champion, x),
            "served": explain_by_occlusion(self.adaptive.predict, x, reference, self.adaptive.version),
            "note": "Explains the models as they are now, which may be newer than the original decision.",
        }

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        """Everything the dashboard needs. ``since`` limits the series to new points."""
        idx = self._labelled()
        monitor = getattr(self.adaptive, "monitor", None)
        p = self.p[1, WARMUP : self.cursor]
        scores = risk_score(p) if len(p) else np.array([])
        hist = np.histogram(scores, np.arange(0, 101, 5))[0] if len(p) else np.zeros(20, int)
        flagged = self.decision[1, WARMUP : self.cursor]
        a = self.adaptive
        out = {
            "config": asdict(self.cfg),
            "warmup": WARMUP,
            "injections": self.injections,
            "status": "finished" if self.finished else "ready",
            "processed": self.cursor - WARMUP,
            "total": self.total - WARMUP,
            "stream_time": float(self.stream.columns["timestamp"][self.cursor - 1]),
            "alerts": int((flagged > 0).sum()),
            "blocked": int((flagged == 2).sum()),
            "reviewed": int((flagged == 1).sum()),
            "confirmed_frauds": int((self.label[idx] == 1).sum()),
            "pending_labels": len(self.feedback),
            "feedback": self.counts,
            "static": self._performance(0, idx) if len(idx) else None,
            "adaptive": self._performance(1, idx) if len(idx) else None,
            "no_system_cost": _num(
                self.cost.do_nothing(self.label[idx], self.stream.columns["amount"][idx]), 1
            ),
            "scoring_us_per_tx": _num(np.median(self.latency_us), 1) if self.latency_us else None,
            "champion": a.version,
            "policy": a.policy.to_dict(),
            "static_policy": self.static.policy.to_dict(),
            "blend": self._blend(),
            "series": self.series[since:],
            "series_total": len(self.series),
            "risk_histogram": hist.tolist(),
            "events": [e.to_dict() for e in monitor.events] if monitor else [],
            "raw_alarms": {k: m.raw_alarms for k, m in monitor.signals.items()} if monitor else {},
            "challenges": a.log,
            "promotions": getattr(a, "promotions", 0),
            "transactions": [self.transaction(i) for i in list(self.recent)[-120:]][::-1],
        }
        out["categories"] = self._categories(idx)
        return out

    def _blend(self) -> dict[str, float]:
        if not isinstance(self.adaptive, HybridStrategy):
            return {}
        names = ["champion", *(m.kind for m in self.adaptive.online)]
        return {k: round(float(w), 4) for k, w in zip(names, self.adaptive.weights, strict=True)}

    def _categories(self, idx: np.ndarray) -> list[dict[str, Any]]:
        """Confirmed fraud by merchant category, for the first and second half of the labels."""
        frauds = idx[self.label[idx] == 1]
        half = len(idx) // 2
        split = idx[half] if len(idx) else 0
        cat = self.stream.columns["category"]
        return [
            {
                "category": name,
                "earlier": int(((cat[frauds] == k) & (frauds < split)).sum()),
                "recent": int(((cat[frauds] == k) & (frauds >= split)).sum()),
            }
            for k, name in enumerate(CATEGORIES)
        ]

    def feature_report(self) -> list[dict[str, Any]]:
        monitor = getattr(self.adaptive, "monitor", None)
        return monitor.feature_report() if monitor else []

    def reveal(self) -> dict[str, Any]:
        """Hidden ground truth. Available only after the run, so it cannot leak into it."""
        if not self.finished:
            raise RuntimeError("ground truth is revealed only after the simulation has finished")
        onsets = [i - WARMUP for i in self.stream.truth.onset_indices]
        monitor = getattr(self.adaptive, "monitor", None)
        kinds: tuple[str, ...] = ("suspected_concept_drift", "performance_degradation")
        if self.scenario == "prior":
            kinds = ("prior_probability_drift",)
        elif self.scenario == "covariate":
            kinds = ("covariate_drift",)
        alarms = [e.sample - WARMUP for e in monitor.events if e.kind in kinds] if monitor else []
        return {
            "scenario": self.scenario,
            "is_concept_drift": self.stream.truth.is_concept_drift,
            "onsets": onsets,
            "expected_event_kinds": kinds,
            "detection": detection_quality(alarms, onsets, 0, self.total - WARMUP),
        }


def _num(v, digits: int = 4) -> float | None:
    v = float(v)
    return round(v, digits) if math.isfinite(v) else None
