"""Baselines on real transactions: the ULB credit card dataset (two days, September 2013).

    python -m experiments.ulb_baseline --csv data/raw/creditcard.csv

The features are anonymised PCA components and customers are not identified, so SentiNel's
behavioural features cannot be built. This study checks the batch and online learners on real
class imbalance with a chronological split. It is not evidence about concept drift.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
import pandas as pd
import xgboost as xgb
from river import compose, drift, forest, linear_model, preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentinel.evaluation.metrics import pr_auc, pr_curve, precision_at_capacity, recall_at_fpr, roc_auc


def summary(y, p) -> dict[str, float]:
    return {
        "pr_auc": round(pr_auc(y, p), 4),
        "roc_auc": round(roc_auc(y, p), 4),
        "recall_at_0.1pct_fpr": round(recall_at_fpr(y, p, 0.001), 4),
        "precision_at_0.2pct_capacity": round(precision_at_capacity(y, p, 0.002), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=Path("data/raw/creditcard.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/ulb.json"))
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    raw_rows = len(df)
    df = df.drop_duplicates().sort_values("Time", kind="stable")
    hour = (df["Time"] / 3600) % 24
    X = df.drop(columns=["Time", "Class"]).assign(
        Amount=np.log1p(df["Amount"]), hour_sin=np.sin(hour * np.pi / 12), hour_cos=np.cos(hour * np.pi / 12)
    ).to_numpy(np.float32)  # fmt: skip
    y = df["Class"].to_numpy()
    cut = int(0.7 * len(y))
    Xt, yt, Xs, ys = X[:cut], y[:cut], X[cut:], y[cut:]
    out, curves = {}, {}

    def record(name, p, seconds):
        out[name] = {**summary(ys, p), "seconds": round(seconds, 1)}
        curves[name] = pr_curve(ys, p, 60)
        print(name, out[name], flush=True)

    t = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
    record("Logistic Regression", lr.fit(Xt, yt).predict_proba(Xs)[:, 1], time.time() - t)
    t = time.time()
    rf = RandomForestClassifier(
        100, max_depth=12, class_weight="balanced_subsample", n_jobs=3, random_state=0
    )
    keep = np.r_[np.flatnonzero(yt), np.random.default_rng(0).choice(np.flatnonzero(yt == 0), 40_000, False)]
    record(
        "Random Forest (undersampled training)",
        rf.fit(Xt[keep], yt[keep]).predict_proba(Xs)[:, 1],
        time.time() - t,
    )
    t = time.time()
    params = {"max_depth": 5, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 2,
              "objective": "binary:logistic", "seed": 0, "nthread": 3}  # fmt: skip
    w = np.where(yt == 1, np.sqrt((yt == 0).sum() / yt.sum()), 1.0)
    booster = xgb.train(params, xgb.DMatrix(Xt, yt, weight=w), 200)
    record("XGBoost", booster.inplace_predict(Xs), time.time() - t)

    # Online models: test-then-train through the evaluation period with immediate labels.
    names = [f"f{i}" for i in range(X.shape[1])]
    online = {
        "Online Logistic Regression": compose.Pipeline(preprocessing.StandardScaler(), linear_model.LogisticRegression()),
        "Adaptive Random Forest": forest.ARFClassifier(n_models=10, seed=0, leaf_prediction="nba", drift_detector=drift.ADWIN(0.002)),
    }  # fmt: skip
    rng = np.random.default_rng(1)
    learn = (y == 1) | (rng.random(len(y)) < 0.05)
    for name, model in online.items():
        t = time.time()
        p = np.zeros(len(ys))
        for i in range(len(y)):
            if i < cut and not learn[i]:
                continue
            x = dict(zip(names, X[i].tolist(), strict=True))
            if i >= cut:
                p[i - cut] = model.predict_proba_one(x).get(1, 0.0)
            if learn[i]:
                model.learn_one(x, int(y[i]))
        record(name, p, time.time() - t)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": "real, anonymised (ULB Machine Learning Group)", "rows": raw_rows,
        "rows_after_deduplication": len(y), "fraud_rate": round(float(y.mean()), 6),
        "split": "chronological 70/30", "test_rows": len(ys), "test_frauds": int(ys.sum()),
        "models": out, "pr_curves": curves,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
