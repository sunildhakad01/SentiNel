"""Incremental models built on River, behind one small interface."""

from __future__ import annotations

import hashlib
import pickle
import zlib
from typing import Any

import numpy as np
from river import compose, drift, forest, linear_model, optim, preprocessing, tree

from sentinel.features.engine import FEATURE_VERSION, as_dict

KINDS = ("logistic", "hoeffding", "arf")


def _build(kind: str, seed: int, **options: Any):
    if kind == "logistic":
        return compose.Pipeline(
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(optim.SGD(options.get("lr", 0.02)), l2=1e-4),
        )
    if kind == "hoeffding":
        return tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-5, leaf_prediction="nba")
    if kind == "arf":
        return forest.ARFClassifier(
            n_models=options.get("n_models", 15),
            max_features=options.get("max_features", 8),
            lambda_value=options.get("lambda_value", 6),
            grace_period=50,
            leaf_prediction="nba",
            drift_detector=drift.ADWIN(delta=0.002),
            warning_detector=drift.ADWIN(delta=0.01),
            seed=seed,
        )
    raise ValueError(f"unknown online model {kind!r}; expected one of {KINDS}")


class OnlineModel:
    """River classifier with majority-class undersampling and the matching prior correction.

    Only a share ``neg_keep`` of legitimate transactions is learned. That inflates the
    predicted odds by ``1 / neg_keep``; predictions divide it out again, so they stay on the
    natural fraud scale (Dal Pozzolo et al., 2015).
    """

    def __init__(self, kind: str = "arf", seed: int = 0, neg_keep: float = 0.2, **options: Any):
        if not 0 < neg_keep <= 1:
            raise ValueError("neg_keep must be in (0, 1]")
        self.kind, self.seed, self.neg_keep, self.options = kind, seed, neg_keep, options
        self.model = _build(kind, seed, **options)
        self.feature_version = FEATURE_VERSION
        self.n_seen = 0
        self.n_learned = 0
        self._rng = np.random.default_rng(seed)

    @property
    def version(self) -> str:
        return f"{self.kind}-online-u{self.n_seen}"

    def predict_one(self, x) -> float:
        q = float(self.model.predict_proba_one(as_dict(x)).get(1, 0.0))
        q = min(max(q, 1e-6), 1 - 1e-6)
        odds = q / (1 - q) * self.neg_keep
        return odds / (1 + odds)

    def predict(self, X) -> np.ndarray:
        return np.array([self.predict_one(x) for x in np.atleast_2d(X)])

    def learn_one(self, x, y: int) -> None:
        self.n_seen += 1
        if y or self.neg_keep >= 1 or self._rng.random() < self.neg_keep:
            self.model.learn_one(as_dict(x), int(y))
            self.n_learned += 1

    def to_bytes(self) -> bytes:
        return zlib.compress(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL), 6)

    @staticmethod
    def from_bytes(raw: bytes, sha256: str) -> OnlineModel:
        """Restore a checkpoint. Unpickling can run code, so the digest is mandatory."""
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("checkpoint checksum mismatch")
        model = pickle.loads(zlib.decompress(raw))  # noqa: S301 - digest verified above
        if not isinstance(model, OnlineModel) or model.feature_version != FEATURE_VERSION:
            raise ValueError("checkpoint is not a compatible online model")
        return model
