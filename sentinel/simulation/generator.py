"""Deterministic synthetic card-transaction generator with controlled drift.

The design follows the Fraud Detection Handbook idea (customers and merchants with stable
profiles, plus explicit fraud mechanisms) and adds *benign lookalikes*: legitimate
transactions that resemble each fraud pattern and occur at a constant rate. When fraudsters
move from one pattern to another, the same region of feature space changes from mostly
legitimate to mostly fraudulent, so P(y|x) itself changes. That is genuine concept drift, not
noise added to the inputs.

Everything produced here is simulated. Ground truth about drift lives in :class:`GroundTruth`
and is never handed to a model or detector.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

GENERATOR_VERSION = "synthetic-v1"
SCENARIOS = ("none", "sudden", "gradual", "incremental", "recurring", "prior", "covariate")
CONCEPT_SCENARIOS = ("sudden", "gradual", "incremental", "recurring")
CATEGORIES = (
    "grocery", "restaurant", "fuel", "retail",
    "electronics", "jewellery", "digital_goods", "gaming", "travel", "money_transfer",
)  # fmt: skip
_LEGIT_CATEGORY_P = np.array([0.27, 0.19, 0.12, 0.19, 0.05, 0.02, 0.06, 0.03, 0.04, 0.03])
_HOURLY = np.array(
    [2, 1, 1, 1, 1, 2, 4, 7, 9, 10, 11, 13, 14, 13, 12, 12, 13, 15, 16, 14, 11, 8, 5, 3], float
)
_START_EPOCH = 1_767_225_600  # 2026-01-01T00:00:00Z, a Thursday
_DAY = 86_400.0


@dataclass(frozen=True)
class FraudPattern:
    """How a family of fraudulent (or lookalike) transactions behaves."""

    amount_mult: float
    p_night: float
    p_online: float
    p_new_device: float
    p_far: float
    burst: float
    category_p: tuple[float, ...]

    def vector(self) -> np.ndarray:
        head = [
            np.log(self.amount_mult), self.p_night, self.p_online,
            self.p_new_device, self.p_far, self.burst,
        ]  # fmt: skip
        return np.array([*head, *self.category_p])


#                         grocery rest. fuel  retail elec. jewel digital gaming travel transfer
CLONED_CARD = FraudPattern(
    4.0, 0.55, 0.15, 0.30, 0.75, 1.3, (0.02, 0.02, 0.04, 0.12, 0.40, 0.25, 0.02, 0.0, 0.13, 0.0)
)
ACCOUNT_TESTING = FraudPattern(
    0.40, 0.30, 0.95, 0.70, 0.05, 3.5, (0.0, 0.02, 0.0, 0.08, 0.02, 0.0, 0.48, 0.38, 0.0, 0.02)
)
SOCIAL_ENGINEERING = FraudPattern(
    2.2, 0.10, 0.70, 0.10, 0.10, 1.1, (0.0, 0.0, 0.0, 0.10, 0.10, 0.05, 0.05, 0.0, 0.05, 0.65)
)
PATTERNS = {
    "cloned_card": CLONED_CARD,
    "account_testing": ACCOUNT_TESTING,
    "social_engineering": SOCIAL_ENGINEERING,
}


@dataclass(frozen=True)
class StreamConfig:
    n_transactions: int = 20_000
    seed: int = 42
    scenario: str = "none"
    onset: float = 0.55
    """Position of the first drift as a fraction of the stream."""
    intensity: float = 1.0
    fraud_rate: float = 0.02
    width: float = 0.25
    """Transition length for gradual and incremental drift (fraction of the stream)."""
    period: float = 0.15
    """Length of each alternating phase for recurring drift (fraction of the stream)."""
    n_customers: int = 1_500
    n_merchants: int = 400
    tx_per_day: int = 4_000
    lookalike_rate: float = 0.012

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario!r}; expected one of {SCENARIOS}")
        if not 100 <= self.n_transactions <= 1_000_000:
            raise ValueError("n_transactions must be between 100 and 1,000,000")
        if not 0 < self.onset < 1 or not 0 <= self.intensity <= 1:
            raise ValueError("onset must be in (0, 1) and intensity in [0, 1]")
        if not 0.001 <= self.fraud_rate <= 0.2:
            raise ValueError("fraud_rate must be between 0.001 and 0.2")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroundTruth:
    """Hidden experimental truth. Used by evaluation code only."""

    scenario: str
    onset_times: list[float] = field(default_factory=list)
    onset_indices: list[int] = field(default_factory=list)

    @property
    def is_concept_drift(self) -> bool:
        return self.scenario in CONCEPT_SCENARIOS


@dataclass
class TransactionStream:
    config: StreamConfig
    columns: dict[str, np.ndarray]
    labels: np.ndarray
    truth: GroundTruth

    def __len__(self) -> int:
        return len(self.labels)

    def record(self, i: int) -> dict[str, Any]:
        """The transaction as a serving system would receive it (never includes the label)."""
        c = self.columns
        return {
            "transaction_id": f"sim-{self.config.seed}-{i:07d}",
            "timestamp": float(c["timestamp"][i]),
            "customer_id": f"C{int(c['customer'][i]):05d}",
            "merchant_id": f"M{int(c['merchant'][i]):04d}",
            "merchant_category": CATEGORIES[int(c["category"][i])],
            "amount": float(c["amount"][i]),
            "is_online": bool(c["online"][i]),
            "device_id": f"D{int(c['device'][i])}",
            "lat": float(c["lat"][i]),
            "lon": float(c["lon"][i]),
        }

    def records(self) -> Iterator[dict[str, Any]]:
        return (self.record(i) for i in range(len(self)))


class _Population:
    def __init__(self, cfg: StreamConfig, rng: np.random.Generator):
        n, m = cfg.n_customers, cfg.n_merchants
        self.activity = rng.gamma(2.0, 1.0, n)
        self.activity /= self.activity.sum()
        self.mu = rng.normal(3.4, 0.45, n)
        self.sigma = rng.uniform(0.35, 0.7, n)
        self.online = rng.beta(2, 5, n)
        self.lat = rng.uniform(40, 48, n)
        self.lon = rng.uniform(-5, 12, n)
        self.merchant_category = rng.choice(len(CATEGORIES), m, p=_LEGIT_CATEGORY_P)
        # Guarantee that every category has at least two merchants.
        self.merchant_category[: 2 * len(CATEGORIES)] = np.repeat(np.arange(len(CATEGORIES)), 2)
        popularity = 1.0 / (rng.permutation(m) + 5.0)
        self.by_category = []
        for k in range(len(CATEGORIES)):
            ids = np.flatnonzero(self.merchant_category == k)
            self.by_category.append((ids, popularity[ids] / popularity[ids].sum()))

    def merchants(self, categories: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(len(categories), dtype=np.int64)
        for k, (ids, p) in enumerate(self.by_category):
            mask = categories == k
            out[mask] = rng.choice(ids, mask.sum(), p=p)
        return out


def _diurnal(day_position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Map a uniform position in days to seconds, following the hourly activity profile."""
    day = np.floor(day_position)
    cdf = np.concatenate([[0.0], np.cumsum(_HOURLY) / _HOURLY.sum()])
    return (day + np.interp(day_position - day, cdf, np.arange(25) / 24.0)) * _DAY


def _drift_progress(cfg: StreamConfig, pos: np.ndarray) -> np.ndarray:
    """Share of the new concept at each stream position, in [0, 1] before intensity."""
    if cfg.scenario == "sudden":
        return (pos >= cfg.onset).astype(float)
    if cfg.scenario in ("gradual", "incremental"):
        return np.clip((pos - cfg.onset) / cfg.width, 0.0, 1.0)
    if cfg.scenario == "recurring":
        phase = np.floor((pos - cfg.onset) / cfg.period)
        return ((pos >= cfg.onset) & (phase % 2 == 0)).astype(float)
    return np.zeros_like(pos)


def _legit(cfg: StreamConfig, pop: _Population, pos: np.ndarray, rng: np.random.Generator):
    n = len(pos)
    cust = rng.choice(cfg.n_customers, n, p=pop.activity)
    category = rng.choice(len(CATEGORIES), n, p=_LEGIT_CATEGORY_P)
    online = rng.random(n) < np.where(np.isin(category, [6, 7, 9]), 0.95, pop.online[cust])
    far = rng.random(n) < 0.02
    return {
        "pos": pos,
        "timestamp": _diurnal(pos * cfg.n_transactions / cfg.tx_per_day, rng),
        "customer": cust,
        "category": category,
        "amount": np.exp(pop.mu[cust] + pop.sigma[cust] * rng.standard_normal(n)),
        "online": online,
        "new_device": rng.random(n) < 0.02,
        "far": far,
        "label": np.zeros(n, dtype=np.int64),
    }


def _patterned(
    cfg: StreamConfig,
    pop: _Population,
    pos: np.ndarray,
    params: np.ndarray,
    label: int,
    rng: np.random.Generator,
):
    """Emit bursts of transactions, one parameter vector per burst."""
    size = 1 + rng.poisson(np.maximum(params[:, 5] - 1.0, 0.0))
    rep = np.repeat(np.arange(len(pos)), size.astype(np.intp))  # intp: 32-bit in browsers
    n = len(rep)
    p = params[rep]
    cust = rng.choice(cfg.n_customers, len(pos), p=pop.activity)[rep]
    days = pos * cfg.n_transactions / cfg.tx_per_day
    base = _diurnal(days, rng)
    night = rng.random(len(pos)) < params[:, 1]
    shifted = (np.floor(days) + rng.uniform(0.0, 5.0, len(pos)) / 24.0) * _DAY
    # Moving a burst to night-time must not carry it across a drift boundary.
    onset = _diurnal(np.array([cfg.onset * cfg.n_transactions / cfg.tx_per_day]), rng)[0]
    boundary = (shifted < onset) != (base < onset)
    if cfg.scenario == "recurring":
        boundary |= _progress_at(cfg, shifted) != _progress_at(cfg, base)
    start = np.where(night & ~boundary, shifted, base)
    order = np.concatenate([np.arange(k) for k in size]) if n else np.empty(0)
    cum = np.cumsum(p[:, 6:], axis=1)
    category = (rng.random(n)[:, None] > cum / cum[:, -1:]).sum(axis=1).clip(0, 9)
    return {
        "pos": pos[rep],
        "timestamp": start[rep] + order * rng.uniform(60, 420, n),
        "customer": cust,
        "category": category,
        "amount": np.exp(pop.mu[cust] + p[:, 0] + 0.45 * rng.standard_normal(n)),
        "online": rng.random(n) < p[:, 2],
        "new_device": rng.random(n) < p[:, 3],
        "far": rng.random(n) < p[:, 4],
        "label": np.full(n, label, dtype=np.int64),
    }


def _progress_at(cfg: StreamConfig, seconds: np.ndarray) -> np.ndarray:
    return _drift_progress(cfg, seconds / _DAY * cfg.tx_per_day / cfg.n_transactions)


def _fraud_params(cfg: StreamConfig, pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    old, new = CLONED_CARD.vector(), ACCOUNT_TESTING.vector()
    share = cfg.intensity * _drift_progress(cfg, pos)
    if cfg.scenario == "incremental":  # the pattern itself morphs
        params = old + share[:, None] * (new - old)
    else:  # individual frauds come from the old or the new pattern
        params = np.where((rng.random(len(pos)) < share)[:, None], new, old)
    background = rng.random(len(pos)) < 0.10
    params[background] = SOCIAL_ENGINEERING.vector()
    return params


def generate_stream(cfg: StreamConfig) -> TransactionStream:
    """Generate a chronological stream of exactly ``cfg.n_transactions`` transactions."""
    rng = np.random.default_rng(cfg.seed)
    pop = _Population(cfg, rng)
    n = cfg.n_transactions
    # Covariate drift is created by selecting on x alone from a denser pool after onset.
    dense = 3.0 if cfg.scenario == "covariate" else 1.0
    parts = []
    for lo, hi, density in ((0.0, cfg.onset, 1.0), (cfg.onset, 1.0, dense)):
        total = (hi - lo) * n * density
        rate = cfg.fraud_rate
        if cfg.scenario == "prior" and lo > 0:
            rate = min(0.3, cfg.fraud_rate * (1 + 4 * cfg.intensity))
        parts.append(_legit(cfg, pop, rng.uniform(lo, hi, int(total * 1.02)), rng))
        fraud_pos = np.sort(rng.uniform(lo, hi, int(total * rate * 2)))
        params = _fraud_params(cfg, fraud_pos, rng)
        # Thin bursts so that fraudulent *transactions* match the requested rate.
        keep = rng.random(len(fraud_pos)) < 0.5 / params[:, 5]
        parts.append(_patterned(cfg, pop, fraud_pos[keep], params[keep], 1, rng))
        for pattern in (CLONED_CARD, ACCOUNT_TESTING):
            k = rng.poisson(total * cfg.lookalike_rate / 2 / pattern.burst)
            look = rng.uniform(lo, hi, k)
            parts.append(_patterned(cfg, pop, look, np.tile(pattern.vector(), (k, 1)), 0, rng))
    cols = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    onset_time = float(_diurnal(np.array([cfg.onset * n / cfg.tx_per_day]), rng)[0])
    cols = _select(cfg, cols, onset_time, rng)

    m = len(cols["label"])
    cust = cols["customer"]
    far, jitter = cols.pop("far"), rng.normal(0, 0.05, (2, m))
    cols["lat"] = pop.lat[cust] + jitter[0] + far * rng.normal(0, 6, m)
    cols["lon"] = pop.lon[cust] + jitter[1] + far * rng.normal(0, 9, m)
    cols["merchant"] = pop.merchants(cols["category"], rng)
    cols["device"] = np.where(
        cols.pop("new_device"), 1_000_000 + np.arange(m), cust * 2 + (rng.random(m) < 0.25)
    )
    cols["amount"] = np.round(np.clip(cols["amount"], 0.5, 20_000), 2)
    cols["timestamp"] = _START_EPOCH + cols["timestamp"]
    labels = cols.pop("label")
    cols.pop("pos")
    truth = GroundTruth(cfg.scenario)
    if cfg.scenario != "none" and cfg.intensity > 0:
        positions = [cfg.onset]
        if cfg.scenario == "recurring":
            k = 1
            while cfg.onset + k * cfg.period < 0.98:
                positions.append(cfg.onset + k * cfg.period)
                k += 1
        times = _START_EPOCH + _diurnal(np.array(positions) * n / cfg.tx_per_day, rng)
        truth.onset_times = [float(t) for t in times]
        truth.onset_indices = [int(i) for i in np.searchsorted(cols["timestamp"], times)]
    return TransactionStream(cfg, cols, labels, truth)


def _select(cfg, cols, onset_time: float, rng) -> dict[str, np.ndarray]:
    n = cfg.n_transactions
    order = np.argsort(cols["timestamp"], kind="stable")
    cols = {k: v[order] for k, v in cols.items()}
    if cfg.scenario == "covariate":
        post = np.flatnonzero(cols["timestamp"] >= onset_time)
        pre = np.flatnonzero(cols["timestamp"] < onset_time)
        # Acceptance depends on observable features only, so P(y|x) is unchanged.
        x = 1.6 * cols["online"][post] + 0.9 * (np.log(cols["amount"][post]) - 3.4)
        w = np.exp(np.clip(cfg.intensity * x, -3, 3))
        take = min(len(post), max(n - len(pre), 0))
        chosen = rng.choice(post, take, replace=False, p=w / w.sum())
        idx = np.sort(np.concatenate([pre, chosen]))
    else:
        idx = np.arange(len(order))
    excess = len(idx) - n
    if excess < 0:
        raise RuntimeError("generator produced too few transactions")  # guarded by the 2% margin
    # Drop the surplus uniformly at random so the stream length is exact and unbiased.
    drop = rng.choice(len(idx), excess, replace=False)
    idx = np.delete(idx, drop)
    return {k: v[idx] for k, v in cols.items()}
