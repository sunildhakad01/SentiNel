"""Scikit-learn baselines. Research and CI only: the deployed backend never imports this."""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentinel.models.calibration.calibrators import PlattCalibrator
from sentinel.risk.decision import CostModel, Policy, optimise_policy


def make_estimator(kind: str, seed: int = 0, class_weight: str | None = "balanced"):
    if kind == "dummy":
        return DummyClassifier(strategy="prior")
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight=class_weight, max_iter=1000))
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=3, n_jobs=1, random_state=seed,
            class_weight="balanced_subsample" if class_weight else None,
        )  # fmt: skip
    raise ValueError(f"unknown baseline {kind!r}")


class SklearnModel:
    """A fitted estimator with calibration and a policy, matching ``BatchModel.predict``."""

    def __init__(self, estimator, calibrator: PlattCalibrator, policy: Policy, version: str):
        self.estimator, self.calibrator = estimator, calibrator
        self.policy, self.version = policy, version

    def predict(self, X) -> np.ndarray:
        return self.calibrator.transform(self.estimator.predict_proba(np.atleast_2d(X))[:, 1])


def train_baseline(kind: str, X, y, amount, *, cost: CostModel | None = None, seed: int = 0,
                   tail: float = 0.25, resample: str | None = None,
                   class_weight: str | None = "balanced") -> SklearnModel:  # fmt: skip
    cut = int(len(y) * (1 - tail))
    Xt, yt = X[:cut], y[:cut]
    if resample:  # training rows only, after the chronological split
        Xt, yt = resample_training(Xt, yt, resample, seed)
        class_weight = None
    estimator = make_estimator(kind, seed, class_weight).fit(Xt, yt)
    raw = estimator.predict_proba(X[cut:])[:, 1]
    calibrator = PlattCalibrator() if kind == "dummy" else PlattCalibrator().fit(raw, y[cut:])
    policy = optimise_policy(y[cut:], calibrator.transform(raw), amount[cut:], cost or CostModel())
    return SklearnModel(estimator, calibrator, policy, f"{kind}-static")


def resample_training(X, y, method: str, seed: int = 0, ratio: float = 0.2):
    """Rebalance *training* data so that frauds are ``ratio`` times the legitimate rows."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if method == "undersample":
        keep = rng.choice(neg, min(len(neg), int(len(pos) / ratio)), replace=False)
        idx = rng.permutation(np.r_[pos, keep])
        return X[idx], y[idx]
    if method == "smote":
        need = int(ratio * len(neg)) - len(pos)
        scale = X.std(axis=0) + 1e-9
        nn = NearestNeighbors(n_neighbors=min(6, len(pos))).fit(X[pos] / scale)
        neighbours = nn.kneighbors(X[pos] / scale, return_distance=False)[:, 1:]
        base = rng.integers(0, len(pos), need)
        other = neighbours[base, rng.integers(0, neighbours.shape[1], need)]
        synthetic = X[pos[base]] + rng.random((need, 1)) * (X[pos[other]] - X[pos[base]])
        Xn, yn = np.r_[X, synthetic], np.r_[y, np.ones(need, y.dtype)]
        order = rng.permutation(len(yn))
        return Xn[order], yn[order]
    raise ValueError(f"unknown resampling method {method!r}")
