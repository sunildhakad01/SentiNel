"""Schema and quality checks applied before a transaction reaches the feature engine."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from sentinel.simulation.generator import CATEGORIES

REQUIRED = (
    "transaction_id", "timestamp", "customer_id", "merchant_id", "merchant_category", "amount",
)  # fmt: skip
DEFAULTS: dict[str, Any] = {"is_online": False, "device_id": "unknown", "lat": 0.0, "lon": 0.0}


class ValidationError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def normalise_timestamp(value: Any) -> float:
    """Accept epoch seconds or ISO-8601 with an explicit offset; return UTC epoch seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must carry a UTC offset")
    return parsed.timestamp()


def validate_transaction(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean transaction or raise :class:`ValidationError` listing every problem."""
    problems = [f"missing field: {k}" for k in REQUIRED if raw.get(k) in (None, "")]
    if problems:
        raise ValidationError(problems)
    tx = {**DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    try:
        tx["timestamp"] = normalise_timestamp(tx["timestamp"])
    except ValueError as exc:
        problems.append(f"timestamp: {exc}")
    for name, lo, hi in (("amount", 0.0, 1e6), ("lat", -90, 90), ("lon", -180, 180)):
        try:
            tx[name] = float(tx[name])
        except (TypeError, ValueError):
            problems.append(f"{name}: not a number")
            continue
        if not math.isfinite(tx[name]) or not lo <= tx[name] <= hi:
            problems.append(f"{name}: outside [{lo}, {hi}]")
    if tx["merchant_category"] not in CATEGORIES:
        problems.append(f"merchant_category: unknown value {tx['merchant_category']!r}")
    if problems:
        raise ValidationError(problems)
    return tx


class DuplicateFilter:
    """Remembers recent transaction ids in bounded memory."""

    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self._seen: OrderedDict[str, None] = OrderedDict()

    def is_duplicate(self, transaction_id: str) -> bool:
        if transaction_id in self._seen:
            return True
        self._seen[transaction_id] = None
        if len(self._seen) > self.capacity:
            self._seen.popitem(last=False)
        return False
