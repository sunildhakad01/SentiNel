"""Train, compare and register batch models on the synthetic development stream.

    python -m scripts.train_champion --trials 20

Chronological split: 60% fit and tune, 20% selection, 20% test. The registry decides whether
the new model replaces the current champion.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import optuna

from sentinel.evaluation.metrics import evaluate, pr_auc
from sentinel.evaluation.prequential import enforce_capacity, prepare
from sentinel.features.engine import FEATURE_VERSION
from sentinel.feedback.scheduler import LabelDelay
from sentinel.models.batch.baselines import train_baseline
from sentinel.models.batch.xgb import BatchModel, train_batch_model
from sentinel.registry.registry import JsonStore, ModelRecord, ModelRegistry, load_artifact, sha256
from sentinel.retraining.champion import PromotionCriteria, judge
from sentinel.risk.decision import CostModel
from sentinel.simulation.generator import GENERATOR_VERSION, StreamConfig

COST = CostModel()


def tune(X, y, amount, trials: int, seed: int) -> tuple[dict, float]:
    """Bounded search; each trial is scored on the newest 25% of the fitting window."""
    cut = int(0.75 * len(y))

    def objective(t: optuna.Trial) -> float:
        params = {
            "max_depth": t.suggest_int("max_depth", 3, 7),
            "eta": t.suggest_float("eta", 0.03, 0.2, log=True),
            "min_child_weight": t.suggest_float("min_child_weight", 1, 10, log=True),
            "lambda": t.suggest_float("lambda", 0.5, 10, log=True),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "num_rounds": t.suggest_int("num_rounds", 80, 300, step=20),
        }
        m = train_batch_model(X[:cut], y[:cut], amount[:cut], params=params, seed=seed,
                              calibrate=False, tune_policy=False)  # fmt: skip
        return pr_auc(y[cut:], m.predict(X[cut:]))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study.best_params, float(study.best_value)


def latency(model, X, repeats: int = 400) -> dict[str, float]:
    t = []
    for i in range(repeats):
        t0 = time.perf_counter()
        model.predict(X[i : i + 1])
        t.append((time.perf_counter() - t0) * 1e3)
    return {"p50_ms": round(float(np.median(t)), 4), "p95_ms": round(float(np.quantile(t, 0.95)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=7, help="development seed; benchmarks use 101+")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--version", default=None)
    ap.add_argument("--out", type=Path, default=Path("artifacts/champion"))
    ap.add_argument("--report", type=Path, default=Path("reports/training.json"))
    ap.add_argument("--dry-run", action="store_true", help="evaluate without touching the registry")
    a = ap.parse_args()

    cfg = StreamConfig(a.n, seed=a.seed)
    ps = prepare(cfg, LabelDelay(6))
    fit_end, sel_end = int(0.6 * a.n), int(0.8 * a.n)
    fit, sel, test = slice(0, fit_end), slice(fit_end, sel_end), slice(sel_end, a.n)
    X, y, amount = ps.X, ps.y, ps.amount
    best, tuned = tune(X[fit], y[fit], amount[fit], a.trials, a.seed)

    models, durations = {}, {}

    def add(name, build):
        t0 = time.perf_counter()
        models[name] = build()
        durations[name] = round(time.perf_counter() - t0, 3)

    base = (X[fit], y[fit], amount[fit])
    version = a.version or f"xgb-{datetime.now(UTC):%Y%m%d}-{a.seed}"
    add("Dummy (prior)", lambda: train_baseline("dummy", *base))
    add("Logistic Regression", lambda: train_baseline("logistic", *base))
    add("Random Forest", lambda: train_baseline("random_forest", *base))
    add(
        "Random Forest + undersampling",
        lambda: train_baseline("random_forest", *base, resample="undersample"),
    )
    add(
        "Random Forest + SMOTE (train only)", lambda: train_baseline("random_forest", *base, resample="smote")
    )
    add("XGBoost (defaults)", lambda: train_batch_model(*base, version="defaults"))
    add("XGBoost (unweighted)", lambda: train_batch_model(*base, class_weighting=False))
    add("XGBoost (tuned)", lambda: train_batch_model(*base, params=best, version=version))

    rows = {}
    for name, m in models.items():
        r = {}
        for split_name, s in (("selection", sel), ("test", test)):
            p = m.predict(X[s])
            d = enforce_capacity(m.policy.decide(p), COST.review_capacity)
            r[split_name] = {
                **{k: round(v, 4) for k, v in evaluate(y[s], p, d > 0).items()},
                "total_cost": round(COST.breakdown(y[s], amount[s], d)["total_cost"], 1),
            }
        r["train_seconds"], r["latency"] = durations[name], latency(m, X)
        r["policy"] = m.policy.to_dict()
        if isinstance(m, BatchModel):
            r["size_kb"] = round(len(m.to_bytes()) / 1024, 1)
        rows[name] = r
    # Selection uses the middle split only. The test split is reported, never used to choose.
    xgbs = {k: v for k, v in models.items() if isinstance(v, BatchModel)}
    chosen = max(xgbs, key=lambda k: rows[k]["selection"]["pr_auc"])
    model = xgbs[chosen]
    model.version = version

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "data": "simulated",
        "dataset": f"{GENERATOR_VERSION}/seed{a.seed}/n{a.n}", "features": FEATURE_VERSION,
        "fraud_rate": round(float(y.mean()), 5), "optuna": {"trials": a.trials, "best_params": best, "tuning_pr_auc": round(tuned, 4)},
        "models": rows, "selected": chosen, "version": version,
    }  # fmt: skip
    contributions = np.abs(model.contributions(X[test][:4000])[:, :-1]).mean(axis=0)
    from sentinel.features.engine import FEATURE_NAMES

    report["global_importance"] = {
        k: round(float(v), 4)
        for k, v in sorted(zip(FEATURE_NAMES, contributions, strict=True), key=lambda kv: -kv[1])
    }

    registry = ModelRegistry(JsonStore(a.out / "registry.json"))
    champion = registry.champion()
    raw = model.to_bytes()
    criteria = PromotionCriteria()
    decision = {"accepted": True, "reasons": ["first champion: there is no incumbent"], "metrics": {}}
    if champion:
        incumbent = BatchModel.from_bytes(load_artifact(a.out / champion.artifact_uri, champion.checksum))
        decision = judge(incumbent, model, X[test], y[test], amount[test], criteria, COST).to_dict()
    report["promotion"] = decision
    log_mlflow(report, model.params)
    if not a.dry_run:
        a.out.mkdir(parents=True, exist_ok=True)
        uri = f"{version}.json"
        registry.register(ModelRecord(
            version, "xgboost", "candidate", uri, sha256(raw), report["generated_at"], report["dataset"],
            FEATURE_VERSION, model.params, rows[chosen]["test"], criteria.__dict__,
        ))  # fmt: skip
        (a.out / uri).write_bytes(raw)
        registry.submit(version)
        if decision["accepted"]:
            registry.promote(version, "; ".join(decision["reasons"]))
        else:
            registry.reject(version, "; ".join(decision["reasons"]))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1))
    for k, v in rows.items():
        t = v["test"]
        print(
            f"{k:36} PR-AUC {t['pr_auc']:.3f} R@1%FPR {t['recall_at_1pct_fpr']:.3f} cost {t['total_cost']:.0f}"
        )
    print("selected", chosen, "->", decision["accepted"], decision["reasons"])


def log_mlflow(report: dict, params: dict) -> None:
    """Track the run when MLflow is installed and configured (CI and local research)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_experiment("sentinel-champion")
    with mlflow.start_run(run_name=report["version"]):
        mlflow.log_params({**params, "dataset": report["dataset"], "features": report["features"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in report["models"][report["selected"]]["test"].items()})
        mlflow.log_dict(report, "training_report.json")


if __name__ == "__main__":
    main()
