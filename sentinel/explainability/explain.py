"""Explanations computed from real model contributions.

* XGBoost: exact TreeSHAP through the booster's own ``pred_contribs`` (the tests check it
  against the ``shap`` package). Contributions plus bias add up to the raw log-odds.
* Online models: TreeSHAP does not support River forests, so we use *occlusion*. Each feature is
  replaced by a reference value and the change in log-odds is reported. These values do not sum
  to the prediction, and the output says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sentinel.features.engine import FEATURE_NAMES
from sentinel.models.batch.xgb import BatchModel
from sentinel.models.calibration.calibrators import logit, sigmoid

DESCRIPTIONS = {
    "amount_log": "transaction amount",
    "amount_ratio": "amount relative to the customer's average",
    "amount_z": "amount deviation from the customer's history",
    "hour_sin": "time of day",
    "hour_cos": "time of day",
    "is_night": "night-time activity",
    "is_weekend": "weekend activity",
    "secs_since_prev_log": "time since the previous transaction",
    "count_1h": "transactions in the last hour",
    "count_24h": "transactions in the last 24 hours",
    "sum_24h_log": "spending in the last 24 hours",
    "merchant_count_24h_log": "merchant activity",
    "merchant_fraud_rate": "merchant's confirmed fraud rate",
    "geo_distance_log": "distance from the customer's usual location",
    "is_online": "online channel",
    "new_device": "unrecognised device",
    "cat_high_value": "high-value merchant category",
    "cat_digital": "digital goods or gaming",
    "cat_transfer": "money transfer",
    "history_log": "length of customer history",
}


def _rows(x, values, top: int) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(values))[:top]
    return [
        {
            "feature": FEATURE_NAMES[i],
            "description": DESCRIPTIONS[FEATURE_NAMES[i]],
            "value": round(float(x[i]), 4),
            "contribution": round(float(values[i]), 4),
        }
        for i in order
    ]


def explain_batch(model: BatchModel, x, top: int = 8) -> dict[str, Any]:
    c = model.contributions(x)[0]
    raw = float(c.sum())
    return {
        "method": "treeshap",
        "model": model.version,
        "units": "log-odds before calibration",
        "additive": True,
        "base_value": round(float(c[-1]), 4),
        "raw_log_odds": round(raw, 4),
        "raw_probability": round(float(sigmoid(raw)), 5),
        "probability": round(float(model.predict(x)[0]), 5),
        "contributions": _rows(np.asarray(x), c[:-1], top),
    }


def explain_by_occlusion(predict, x, reference, version: str, top: int = 8) -> dict[str, Any]:
    """``predict`` maps a matrix to probabilities; ``reference`` is a typical feature vector."""
    x, reference = np.asarray(x, np.float32), np.asarray(reference, np.float32)
    variants = np.tile(x, (len(x) + 1, 1))
    variants[np.arange(1, len(x) + 1), np.arange(len(x))] = reference
    p = np.asarray(predict(variants))
    return {
        "method": "occlusion",
        "model": version,
        "units": "change in log-odds when the feature is set to its reference value",
        "additive": False,
        "probability": round(float(p[0]), 5),
        "contributions": _rows(x, logit(p[0]) - logit(p[1:]), top),
    }
