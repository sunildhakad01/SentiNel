"""Point-in-time feature engine shared by training, benchmarking and serving.

``compute`` reads state built from strictly earlier transactions; ``observe`` then adds the
transaction to that state. Label-dependent features change only through ``observe_label``,
which callers invoke when a label *arrives*. One implementation for every path is what
guarantees training-serving consistency.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Mapping
from typing import Any

import numpy as np

FEATURE_VERSION = "fv1"
FEATURE_NAMES: tuple[str, ...] = (
    "amount_log", "amount_ratio", "amount_z", "hour_sin", "hour_cos", "is_night", "is_weekend",
    "secs_since_prev_log", "count_1h", "count_24h", "sum_24h_log", "merchant_count_24h_log",
    "merchant_fraud_rate", "geo_distance_log", "is_online", "new_device",
    "cat_high_value", "cat_digital", "cat_transfer", "history_log",
)  # fmt: skip
N_FEATURES = len(FEATURE_NAMES)
_HIGH_VALUE = {"electronics", "jewellery", "travel"}
_DIGITAL = {"digital_goods", "gaming"}
_HOUR, _DAY = 3_600.0, 86_400.0
_PRIOR_FRAUD, _PRIOR_WEIGHT = 0.02, 50.0


class _Customer:
    __slots__ = ("count", "devices", "last", "lat", "lon", "m2", "mean", "window")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.last = 0.0
        self.window: deque[tuple[float, float]] = deque()
        self.lat = 0.0
        self.lon = 0.0
        self.devices: OrderedDict[str, None] = OrderedDict()


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Equirectangular distance: accurate enough for a consistency signal, and cheap."""
    x = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    return 6371.0 * math.hypot(x, math.radians(lat2 - lat1))


class FeatureEngine:
    """Bounded-memory streaming state (least recently active customers are evicted)."""

    def __init__(self, max_customers: int = 20_000):
        self.max_customers = max_customers
        self._customers: OrderedDict[str, _Customer] = OrderedDict()
        self._merchants: dict[str, deque[float]] = {}
        self._merchant_labels: dict[str, list[float]] = {}

    def compute(self, tx: Mapping[str, Any]) -> list[float]:
        ts, amount = float(tx["timestamp"]), float(tx["amount"])
        c = self._customers.get(tx["customer_id"])
        hour = (ts % _DAY) / _HOUR
        weekday = int(ts // _DAY + 3) % 7  # the epoch was a Thursday; Monday is 0
        ratio, z, since, c1, c24, s24, dist, new_device, hist = 1.0, 0.0, _DAY * 7, 0, 0, 0.0, 0.0, 0.0, 0
        if c is not None and c.count:
            hist = c.count
            ratio = amount / max(c.mean, 1.0)
            if c.count > 2:
                std = math.sqrt(c.m2 / (c.count - 1))
                z = (amount - c.mean) / max(std, 0.1 * c.mean, 1.0)
            since = max(ts - c.last, 0.0)
            for t, a in reversed(c.window):
                if ts - t > _DAY:
                    break
                c24 += 1
                s24 += a
                c1 += ts - t <= _HOUR
            dist = _km(c.lat, c.lon, float(tx["lat"]), float(tx["lon"]))
            new_device = float(tx["device_id"] not in c.devices)
        merchant = self._merchants.get(tx["merchant_id"], ())
        m24 = sum(1 for t in merchant if ts - t <= _DAY)
        frauds, labelled = self._merchant_labels.get(tx["merchant_id"], (0.0, 0.0))
        cat = tx["merchant_category"]
        angle = 2 * math.pi * hour / 24
        return [
            math.log1p(amount),
            min(ratio, 50.0),
            max(-10.0, min(z, 30.0)),
            math.sin(angle),
            math.cos(angle),
            float(hour < 5),
            float(weekday >= 5),
            math.log1p(since),
            float(c1),
            float(c24),
            math.log1p(s24),
            math.log1p(m24),
            (frauds + _PRIOR_FRAUD * _PRIOR_WEIGHT) / (labelled + _PRIOR_WEIGHT),
            math.log1p(dist),
            float(bool(tx["is_online"])),
            new_device,
            float(cat in _HIGH_VALUE),
            float(cat in _DIGITAL),
            float(cat == "money_transfer"),
            math.log1p(hist),
        ]

    def observe(self, tx: Mapping[str, Any]) -> None:
        ts, amount = float(tx["timestamp"]), float(tx["amount"])
        key = tx["customer_id"]
        c = self._customers.get(key)
        if c is None:
            c = self._customers[key] = _Customer()
            if len(self._customers) > self.max_customers:
                self._customers.popitem(last=False)
        else:
            self._customers.move_to_end(key)
        c.count += 1
        delta = amount - c.mean
        c.mean += delta / c.count
        c.m2 += delta * (amount - c.mean)
        # Slow-moving centroid: robust to a single far-away transaction.
        w = 1.0 / min(c.count, 20)
        c.lat += w * (float(tx["lat"]) - c.lat)
        c.lon += w * (float(tx["lon"]) - c.lon)
        c.last = max(c.last, ts)
        c.window.append((ts, amount))
        while c.window and ts - c.window[0][0] > _DAY:
            c.window.popleft()
        c.devices[tx["device_id"]] = None
        c.devices.move_to_end(tx["device_id"])
        if len(c.devices) > 8:
            c.devices.popitem(last=False)
        m = self._merchants.setdefault(tx["merchant_id"], deque(maxlen=500))
        m.append(ts)
        while m and ts - m[0] > _DAY:
            m.popleft()

    def process(self, tx: Mapping[str, Any]) -> list[float]:
        features = self.compute(tx)
        self.observe(tx)
        return features

    def observe_label(self, merchant_id: str, label: int, previous: int | None = None) -> None:
        """Record an arrived label; ``previous`` replaces an earlier, corrected label."""
        stats = self._merchant_labels.setdefault(merchant_id, [0.0, 0.0])
        if previous is None:
            stats[1] += 1
            stats[0] += label
        else:
            stats[0] += label - previous


def as_dict(features) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, np.asarray(features, dtype=float).tolist(), strict=True))
