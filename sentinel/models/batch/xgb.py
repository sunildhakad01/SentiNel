"""Batch XGBoost model with calibration, a decision policy and a JSON artifact format."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xgboost as xgb

from sentinel.features.engine import FEATURE_NAMES, FEATURE_VERSION
from sentinel.models.calibration.calibrators import PlattCalibrator, calibrator_from_dict
from sentinel.risk.decision import CostModel, Policy, optimise_policy

# Rounded optimum of a 20-trial Optuna search on development seed 7 (scripts/train_champion.py).
DEFAULT_PARAMS: dict[str, Any] = {
    "max_depth": 4,
    "eta": 0.035,
    "subsample": 0.8,
    "colsample_bytree": 0.65,
    "min_child_weight": 1.4,
    "lambda": 8.0,
    "num_rounds": 120,
}


@dataclass
class BatchModel:
    booster: xgb.Booster
    calibrator: Any = field(default_factory=PlattCalibrator)
    policy: Policy = field(default_factory=Policy)
    version: str = "unversioned"
    params: dict[str, Any] = field(default_factory=dict)
    feature_version: str = FEATURE_VERSION
    n_train: int = 0

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, np.float32))
        return self.calibrator.transform(self.booster.inplace_predict(X))

    def contributions(self, X) -> np.ndarray:
        """Exact TreeSHAP values in log-odds; the last column is the bias term."""
        X = np.atleast_2d(np.asarray(X, np.float32))
        return self.booster.predict(xgb.DMatrix(X), pred_contribs=True)

    def to_bytes(self) -> bytes:
        payload = {
            "format": "sentinel-xgb-1",
            "version": self.version,
            "feature_version": self.feature_version,
            "feature_names": list(FEATURE_NAMES),
            "params": self.params,
            "n_train": self.n_train,
            "calibrator": self.calibrator.to_dict(),
            "policy": self.policy.to_dict(),
            "booster": json.loads(bytes(self.booster.save_raw("json"))),
        }
        return json.dumps(payload, separators=(",", ":")).encode()

    @classmethod
    def from_bytes(cls, raw: bytes) -> BatchModel:
        d = json.loads(raw)
        if d.get("format") != "sentinel-xgb-1":
            raise ValueError("not a SentiNel batch model artifact")
        if d["feature_version"] != FEATURE_VERSION or d["feature_names"] != list(FEATURE_NAMES):
            raise ValueError(f"artifact expects features {d['feature_version']}")
        booster = xgb.Booster()
        booster.load_model(bytearray(json.dumps(d["booster"]).encode()))
        booster.set_param({"nthread": 1})
        return cls(
            booster, calibrator_from_dict(d["calibrator"]), Policy(**d["policy"]),
            d["version"], d["params"], d["feature_version"], d["n_train"],
        )  # fmt: skip


def train_batch_model(
    X,
    y,
    amount,
    *,
    params: dict[str, Any] | None = None,
    cost: CostModel | None = None,
    weight=None,
    class_weighting: bool = True,
    calibrate: bool = True,
    tune_policy: bool = True,
    tail: float = 0.25,
    seed: int = 0,
    version: str = "unversioned",
) -> BatchModel:
    """Fit on the older part of a chronological window; calibrate and tune on its newest part."""
    X, y = np.asarray(X, np.float32), np.asarray(y)
    n = len(y)
    cut = int(n * (1 - tail)) if (calibrate or tune_policy) else n
    if y[:cut].sum() < 5:
        raise ValueError("not enough fraud labels to train a batch model")
    merged = {**DEFAULT_PARAMS, **(params or {})}
    rounds = int(merged["num_rounds"])
    fit_params = {k: v for k, v in merged.items() if k != "num_rounds"}
    w = np.ones(n) if weight is None else np.asarray(weight, float).copy()
    if class_weighting:
        # The square root is a compromise: full balancing wrecks calibration at 2% fraud.
        w[y == 1] *= np.sqrt((y[:cut] == 0).sum() / max((y[:cut] == 1).sum(), 1))
    booster = xgb.train(
        {**fit_params, "objective": "binary:logistic", "seed": seed, "nthread": 1},
        xgb.DMatrix(X[:cut], y[:cut], weight=w[:cut]),
        rounds,
    )
    model = BatchModel(booster, version=version, params=merged, n_train=cut)
    if cut < n:
        raw = booster.inplace_predict(X[cut:])
        if calibrate:
            model.calibrator = PlattCalibrator().fit(raw, y[cut:])
        if tune_policy:
            p = model.calibrator.transform(raw)
            model.policy = optimise_policy(y[cut:], p, np.asarray(amount)[cut:], cost or CostModel())
    return model
