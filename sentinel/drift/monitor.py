"""Drift intelligence: two separate pipelines, confirmed events and honest labels.

* **Unlabelled pipeline**: feature and score signals. It can report *covariate drift* or
  *prediction drift*. Neither proves that the model got worse.
* **Labelled pipeline**: signals computed after ground truth arrives. A changed fraud rate is
  *prior probability drift*. A change in the miss rate on frauds, or in the false-alarm rate on
  legitimate transactions, is *suspected concept drift*: the false-alarm rate can also move when
  only the inputs move, so read it together with the unlabelled pipeline. A drop in rolling PR-AUC is
  *verified performance degradation*.

A raw detector alarm becomes an event only if a Welch z-test between the reference and current
windows also passes within a persistence limit. That filters one-off alarms.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from river import drift

from sentinel.drift.statistics import compare
from sentinel.evaluation.metrics import pr_auc
from sentinel.features.engine import FEATURE_NAMES

KIND_BY_SIGNAL = {
    "score": "prediction_drift",
    "fraud_rate": "prior_probability_drift",
    "fraud_miss": "suspected_concept_drift",
    "false_alarm": "suspected_concept_drift",
    "pr_auc": "performance_degradation",
}
LABELLED_SIGNALS = ("fraud_rate", "fraud_miss", "false_alarm", "pr_auc")
MONITORED_FEATURES = ("amount_log", "amount_ratio", "count_1h", "is_online", "geo_distance_log")


@dataclass(frozen=True)
class DetectorConfig:
    detectors: tuple[str, ...] = ("adwin", "page_hinkley", "kswin")
    sensitivity: float = 1.0
    """Above 1 detects sooner with more false alarms; below 1 is more conservative."""
    z_confirm: float = 4.0
    persistence: float = 1.0
    """How long an unconfirmed alarm stays pending, in current-window lengths."""
    cooldown: float = 1.0
    """Samples ignored after a confirmed event, in current-window lengths."""


@dataclass(frozen=True)
class SignalSpec:
    name: str
    reference: int
    current: int
    stride: int = 1
    kswin: bool = False
    one_sided: bool = False
    min_shift: float = 0.0
    """Smallest absolute change of the mean that is worth reporting."""
    min_effect: float = 0.0
    """Smallest change in units of the reference standard deviation."""


# Fraud-only signals are sparse (about 1 in 50 transactions), so their windows are short.
# Signals over all traffic need windows of about a day (4,000 transactions by default).
# Anything shorter reports the ordinary day-night cycle as drift.
SPECS = {
    "fraud_miss": SignalSpec("fraud_miss", 80, 25, one_sided=True, min_shift=0.25),
    "false_alarm": SignalSpec("false_alarm", 4000, 2000, one_sided=True, min_shift=0.02),
    "fraud_rate": SignalSpec("fraud_rate", 6000, 4000, min_shift=0.015),
    "score": SignalSpec("score", 1000, 1000, stride=4, kswin=True, min_effect=0.25),
}
FEATURE_SPEC: dict[str, Any] = {"reference": 1000, "current": 1000, "stride": 4, "min_effect": 0.25}


@dataclass
class DriftEvent:
    timestamp: float
    detector: str
    signal: str
    kind: str
    magnitude: float
    severity: str
    reference_mean: float
    current_mean: float
    reference_size: int
    current_size: int
    model_version: str
    labelled: bool
    sample: int
    action: str = "recorded"
    status: str = "open"
    id: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def severity(z: float) -> str:
    z = abs(z)
    return "critical" if z >= 10 else "high" if z >= 7 else "medium" if z >= 5 else "low"


def make_detector(name: str, sensitivity: float = 1.0, sparse: bool = False, seed: int = 7):
    if name == "adwin":
        return drift.ADWIN(
            delta=min(0.002 * sensitivity**2, 0.3), clock=4 if sparse else 32,
            grace_period=10,
        )  # fmt: skip
    if name == "page_hinkley":
        return drift.PageHinkley(
            min_instances=30, delta=0.005, threshold=(6.0 if sparse else 25.0) / sensitivity,
            alpha=0.9999,
        )  # fmt: skip
    if name == "kswin":
        window, stat = (80, 25) if sparse else (400, 100)
        alpha = min((1e-3 if sparse else 1e-5) * sensitivity**2, 0.05)
        return drift.KSWIN(alpha=alpha, window_size=window, stat_size=stat, seed=seed)
    raise ValueError(f"unknown detector {name!r}")


class SignalMonitor:
    """One scalar signal watched by several detectors, each reporting independently."""

    def __init__(self, spec: SignalSpec, cfg: DetectorConfig):
        self.spec, self.cfg = spec, cfg
        self.n = 0
        self.raw_alarms = 0
        self._reset()

    def _reset(self) -> None:
        s = self.spec
        sparse = s.current <= 50
        self.detectors = {
            d: make_detector(d, self.cfg.sensitivity, sparse)
            for d in self.cfg.detectors
            if d != "kswin" or s.kswin
        }
        self.reference: list[float] = []
        self.target = s.reference
        self.current: deque[float] = deque(maxlen=s.current)
        self.pending: dict[str, int] = {}
        self.muted_until = self.n + int(self.cfg.cooldown * s.current)

    @property
    def ready(self) -> bool:
        return len(self.reference) >= self.target and len(self.current) >= self.spec.current

    def seed_reference(self, values: Iterable[float]) -> None:
        """Start from holdout behaviour, so that a new model is monitored immediately."""
        values = [float(v) for v in values][-self.spec.reference :]
        if len(values) < 0.4 * self.spec.reference:
            return
        self.reference, self.target = values, len(values)
        for det in self.detectors.values():
            for v in values:
                det.update(v)
        self.muted_until = self.n

    def z_score(self) -> float:
        a, b = np.asarray(self.reference), np.asarray(self.current)
        # The variance floor stops an all-zero window from producing an infinite z.
        va, vb = max(a.var(), 0.25 / len(a)), max(b.var(), 0.25 / len(b))
        return float((b.mean() - a.mean()) / math.sqrt(va / len(a) + vb / len(b)))

    def update(self, value: float) -> dict[str, Any] | None:
        """Feed one value; return the evidence if an alarm has just been confirmed."""
        self.n += 1
        if self.n % self.spec.stride:
            return None
        if len(self.reference) < self.target:
            self.reference.append(value)
        else:
            self.current.append(value)
        for name, det in self.detectors.items():
            det.update(value)
            if det.drift_detected and self.n >= self.muted_until:
                self.raw_alarms += 1
                self.pending[name] = self.n
        if not self.pending or not self.ready or (self.spec.current > 50 and self.n % 20):
            return None
        limit = int(self.cfg.persistence * self.spec.current * self.spec.stride)
        self.pending = {k: v for k, v in self.pending.items() if self.n - v <= limit}
        if not self.pending:
            return None
        z = self.z_score()
        if (z if self.spec.one_sided else abs(z)) < self.cfg.z_confirm / self.cfg.sensitivity:
            return None
        a, b = np.asarray(self.reference), np.asarray(self.current)
        shift = abs(float(b.mean() - a.mean()))
        if shift < max(self.spec.min_shift, self.spec.min_effect * float(a.std())):
            return None
        evidence = {
            "detector": min(self.pending, key=lambda k: self.pending[k]),
            "agreeing": sorted(self.pending),
            "z": z, "ref_mean": float(a.mean()), "cur_mean": float(b.mean()),
            "ref_size": len(a), "cur_size": len(b), "reference": a, "current": b,
        }  # fmt: skip
        self._reset()
        return evidence


class DriftMonitor:
    """Runs both pipelines for one model and emits :class:`DriftEvent` objects."""

    def __init__(
        self,
        cfg: DetectorConfig | None = None,
        model_version: str = "unversioned",
        features: Sequence[str] = MONITORED_FEATURES,
        unlabelled: bool = True,
    ):
        self.cfg = cfg or DetectorConfig()
        self.model_version = model_version
        self.events: list[DriftEvent] = []
        self.signals = {k: SignalMonitor(SPECS[k], self.cfg) for k in SPECS}
        self.features = {f: FEATURE_NAMES.index(f) for f in features} if unlabelled else {}
        for f in self.features:
            self.signals[f"feature:{f}"] = SignalMonitor(SignalSpec(f, **FEATURE_SPEC), self.cfg)
        self.unlabelled = unlabelled
        # Every fourth row, so that 1,000 rows span a whole day of traffic.
        self._ref_x: list[np.ndarray] = []
        self._cur_x: deque[np.ndarray] = deque(maxlen=1000)
        self._seen = 0
        self._perf: deque[tuple[int, float]] = deque(maxlen=2500)
        self._perf_ref: float | None = None
        self._perf_count = 0
        self._rng = np.random.default_rng(0)
        self._degraded = False
        self.listeners: list[Callable[[DriftEvent], None]] = []

    # -- unlabelled pipeline ---------------------------------------------------------------
    def observe_prediction(self, x, p: float, ts: float, sample: int) -> list[DriftEvent]:
        if not self.unlabelled:
            return []
        self._seen += 1
        if self._seen % 4 == 0:
            vec = np.append(np.asarray(x, np.float32), np.float32(p))
            (self._ref_x if len(self._ref_x) < 1000 else self._cur_x).append(vec)
        out = [self._feed("score", math.log10(max(p, 1e-5)), ts, sample)]
        out += [self._feed(f"feature:{f}", float(x[i]), ts, sample) for f, i in self.features.items()]
        return [e for e in out if e]

    # -- labelled pipeline -----------------------------------------------------------------
    def observe_label(self, y: int, p: float, threshold: float, ts: float, sample: int) -> list[DriftEvent]:
        out = [self._feed("fraud_rate", float(y), ts, sample)]
        flagged = p >= threshold
        if y:
            out.append(self._feed("fraud_miss", float(not flagged), ts, sample))
        else:
            out.append(self._feed("false_alarm", float(flagged), ts, sample))
        self._perf.append((y, p))
        self._perf_count += 1
        if self._perf_count % 250 == 0:
            out.append(self._check_performance(ts, sample))
        return [e for e in out if e]

    def _check_performance(self, ts: float, sample: int) -> DriftEvent | None:
        if len(self._perf) < (self._perf.maxlen or 0):
            return None
        y, p = (np.array(v) for v in zip(*self._perf, strict=True))
        if y.sum() < 20:
            return None
        value = pr_auc(y, p)
        if self._perf_ref is None:
            self._perf_ref = value
            return None
        drop = 1 - value / max(self._perf_ref, 1e-9)
        if drop < 0.15:
            self._degraded = False
        if self._degraded or drop < 0.20:
            return None
        # PR-AUC over a few dozen frauds is noisy, so require a bootstrap bound as well.
        draws = self._rng.integers(0, len(y), (60, len(y)))
        upper = np.nanquantile([pr_auc(y[i], p[i]) for i in draws], 0.975)
        if upper > 0.9 * self._perf_ref:
            return None
        self._degraded = True
        level = "critical" if drop >= 0.6 else "high" if drop >= 0.45 else "medium"
        event = DriftEvent(
            ts, "rolling_pr_auc", "pr_auc", KIND_BY_SIGNAL["pr_auc"], round(drop, 3), level,
            round(self._perf_ref, 4), round(value, 4), len(y), len(y), self.model_version,
            True, sample,
        )  # fmt: skip
        return self._emit(event)

    def _feed(self, name: str, value: float, ts: float, sample: int) -> DriftEvent | None:
        ev = self.signals[name].update(value)
        if ev is None:
            return None
        details: dict[str, Any] = {"agreeing_detectors": ev["agreeing"]}
        if name not in LABELLED_SIGNALS:
            details.update(compare(ev["reference"], ev["current"]))
        event = DriftEvent(
            ts, ev["detector"], name, KIND_BY_SIGNAL.get(name, "covariate_drift"),
            round(ev["z"], 2), severity(ev["z"]), round(ev["ref_mean"], 5),
            round(ev["cur_mean"], 5), ev["ref_size"], ev["cur_size"], self.model_version,
            name in LABELLED_SIGNALS, sample, details=details,
        )  # fmt: skip
        return self._emit(event)

    def _emit(self, event: DriftEvent) -> DriftEvent:
        event.id = len(self.events) + 1
        self.events.append(event)
        return event

    def seed_prevalence(self, y) -> None:
        """Take the healthy fraud rate from labels that are already known."""
        self.signals["fraud_rate"].seed_reference(np.asarray(y, float))

    def seed(self, y, p, threshold: float) -> None:
        """Use scores on rows the model was not fitted on as the healthy baseline."""
        y, flagged = np.asarray(y), np.asarray(p) >= threshold
        self.signals["fraud_miss"].seed_reference((~flagged[y == 1]).astype(float))
        self.signals["false_alarm"].seed_reference(flagged[y == 0].astype(float))
        if y.sum() >= 20:
            self._perf_ref = pr_auc(y, p)

    def model_changed(self, version: str) -> None:
        """Restart model-dependent signals: their old reference describes the old model."""
        self.model_version = version
        for name in ("fraud_miss", "false_alarm", "score"):
            self.signals[name]._reset()
        self._perf.clear()
        self._perf_ref, self._degraded = None, False
        for e in self.events:
            if e.status == "open" and e.labelled:
                e.status = "resolved"

    def feature_report(self) -> list[dict[str, Any]]:
        """Reference versus current distribution of every feature, plus the score."""
        if len(self._cur_x) < 250:
            return []
        ref, cur = np.stack(self._ref_x), np.stack(self._cur_x)
        rows = []
        for i, name in enumerate((*FEATURE_NAMES, "prediction_score")):
            # History grows by construction and weekends come and go: both would always "drift".
            if name in ("history_log", "is_weekend"):
                continue
            a, b = ref[:, i], cur[:, i]
            lo, hi = np.quantile(np.r_[a, b], [0.005, 0.995])
            edges = np.linspace(lo, hi if hi > lo else lo + 1, 21)
            rows.append({
                "feature": name, **compare(a, b),
                "edges": np.round(edges, 4).tolist(),
                "reference": np.round(np.histogram(np.clip(a, *edges[[0, -1]]), edges)[0] / len(a), 4).tolist(),
                "current": np.round(np.histogram(np.clip(b, *edges[[0, -1]]), edges)[0] / len(b), 4).tolist(),
            })  # fmt: skip
        return rows
