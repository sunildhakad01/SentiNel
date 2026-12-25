"""Probability calibration with JSON-serialisable state."""

from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class PlattCalibrator:
    """Logistic calibration on the logit scale; stable with few positives."""

    def __init__(self, a: float = 1.0, b: float = 0.0):
        self.a, self.b = a, b

    def fit(self, p, y) -> PlattCalibrator:
        z, y = logit(p), np.asarray(y, float)
        if y.sum() < 5 or y.sum() > len(y) - 5:
            return self
        w = np.array([1.0, 0.0])
        design = np.c_[z, np.ones_like(z)]
        prior = np.diag([1.0, 1e-3])  # weak pull towards the identity map
        for _ in range(50):
            q = sigmoid(design @ w)
            grad = design.T @ (q - y) + prior @ (w - np.array([1.0, 0.0]))
            hess = (design * (q * (1 - q))[:, None]).T @ design + prior
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        if np.isfinite(w).all() and w[0] > 0:  # keep the ranking intact
            self.a, self.b = float(w[0]), float(w[1])
        return self

    def transform(self, p) -> np.ndarray:
        return sigmoid(self.a * logit(p) + self.b)

    def to_dict(self) -> dict:
        return {"kind": "platt", "a": self.a, "b": self.b}


class IsotonicCalibrator:
    def __init__(self, x=(0.0, 1.0), y=(0.0, 1.0)):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)

    def fit(self, p, y) -> IsotonicCalibrator:
        order = np.argsort(p, kind="mergesort")
        fitted = isotonic_regression(np.asarray(y, float)[order]).x
        x = np.asarray(p, float)[order]
        keep = np.r_[True, np.diff(fitted) > 0] | np.r_[np.diff(fitted) > 0, True]
        self.x, self.y = x[keep], fitted[keep]
        return self

    def transform(self, p) -> np.ndarray:
        return np.interp(np.asarray(p, float), self.x, self.y)

    def to_dict(self) -> dict:
        return {"kind": "isotonic", "x": self.x.tolist(), "y": self.y.tolist()}


def calibrator_from_dict(d: dict) -> PlattCalibrator | IsotonicCalibrator:
    if d["kind"] == "platt":
        return PlattCalibrator(d["a"], d["b"])
    if d["kind"] == "isotonic":
        return IsotonicCalibrator(d["x"], d["y"])
    raise ValueError(f"unknown calibrator {d['kind']!r}")
