"""Test-then-train evaluation with delayed labels on a shared, precomputed stream."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sentinel.features.engine import FeatureEngine
from sentinel.feedback.scheduler import LabelDelay
from sentinel.inference.strategies import Batch, Strategy
from sentinel.simulation.generator import StreamConfig, TransactionStream, generate_stream


@dataclass
class PreparedStream:
    """Point-in-time features and label arrival times, identical for every strategy."""

    stream: TransactionStream
    X: np.ndarray
    y: np.ndarray
    amount: np.ndarray
    ts: np.ndarray
    label_ts: np.ndarray
    start: int
    """First evaluated transaction; everything before it is the warm-up period."""


def prepare(cfg: StreamConfig, delay: LabelDelay, warmup: float = 0.3) -> PreparedStream:
    stream = generate_stream(cfg)
    ts = stream.columns["timestamp"]
    label_ts = delay.arrival_times(ts, np.random.default_rng(cfg.seed + 10_000))
    order = np.argsort(label_ts, kind="stable")
    engine = FeatureEngine()
    X = np.empty((len(stream), 20), np.float32)
    k = 0
    for i, tx in enumerate(stream.records()):
        # Only labels that arrived strictly before this transaction can influence it.
        while k < len(order) and label_ts[order[k]] < tx["timestamp"]:
            j = order[k]
            engine.observe_label(f"M{int(stream.columns['merchant'][j]):04d}", int(stream.labels[j]))
            k += 1
        X[i] = engine.process(tx)
    return PreparedStream(
        stream, X, stream.labels, stream.columns["amount"], ts, label_ts, int(warmup * len(stream))
    )


@dataclass
class RunResult:
    strategy: str
    start: int
    p: np.ndarray
    decision: np.ndarray
    y: np.ndarray
    amount: np.ndarray
    ts: np.ndarray
    seconds: float
    learn_seconds: float
    log: list[dict[str, Any]] = field(default_factory=list)


def warm_batch(ps: PreparedStream) -> Batch:
    """Every label that has arrived before the evaluation period begins."""
    now = ps.ts[ps.start]
    idx = np.flatnonzero((np.arange(len(ps.y)) < ps.start) & (ps.label_ts < now))
    return Batch(ps.X[idx], ps.y[idx], ps.amount[idx], ps.ts[idx], np.full(len(idx), np.nan), now, ps.start)


def run_prequential(ps: PreparedStream, strategy: Strategy, chunk: int = 50) -> RunResult:
    """Predict a small chunk, then release only the labels that have arrived by its end."""
    n, start = len(ps.y), ps.start
    p, raw = np.full(n, np.nan), np.full(n, np.nan)
    decision = np.zeros(n, int)
    t0 = time.perf_counter()
    strategy.warm_start(warm_batch(ps))
    learn_seconds = time.perf_counter() - t0
    # Labels of warm-up transactions that are still outstanding arrive during evaluation too.
    waiting = np.flatnonzero(ps.label_ts >= ps.ts[start])
    queue = waiting[np.argsort(ps.label_ts[waiting], kind="stable")]
    q, predict_seconds = 0, 0.0
    for lo in range(start, n, chunk):
        hi = min(lo + chunk, n)
        t0 = time.perf_counter()
        p[lo:hi] = strategy.predict(ps.X[lo:hi])
        raw[lo:hi] = p[lo:hi] if strategy.last_raw is None else strategy.last_raw
        decision[lo:hi] = strategy.policy.decide(p[lo:hi])
        predict_seconds += time.perf_counter() - t0
        strategy.observe(ps.X[lo:hi], p[lo:hi], ps.ts[lo:hi], lo)
        t1 = time.perf_counter()
        now, stop = ps.ts[hi - 1], q
        while stop < len(queue) and ps.label_ts[queue[stop]] <= now and queue[stop] < hi:
            stop += 1
        idx = queue[q:stop]
        q = stop
        idx = idx[idx >= start] if len(idx) else idx  # scored transactions only
        if len(idx):
            strategy.learn(Batch(ps.X[idx], ps.y[idx], ps.amount[idx], ps.ts[idx], p[idx], now, hi, raw[idx]))
            learn_seconds += time.perf_counter() - t1
    s = slice(start, n)
    return RunResult(
        strategy.name, start, p[s], decision[s], ps.y[s], ps.amount[s], ps.ts[s],
        predict_seconds, learn_seconds, strategy.log,
    )  # fmt: skip


def enforce_capacity(decision: np.ndarray, capacity: float, block: int = 1_000) -> np.ndarray:
    """Analysts handle a fixed share per block; reviews beyond it fall back to approval."""
    out = decision.copy()
    limit = round(capacity * block)
    for lo in range(0, len(out), block):
        reviewed = lo + np.flatnonzero(out[lo : lo + block] == 1)
        out[reviewed[limit:]] = 0
    return out
