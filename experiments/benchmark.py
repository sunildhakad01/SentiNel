"""E1-E8 benchmark, delayed-label study, ablations and detector comparison.

    python -m experiments.benchmark --profile quick
    python -m experiments.benchmark --profile research --part main

Every strategy in a (scenario, seed) cell sees the same features and label arrival times.
Evaluation seeds (101+) are disjoint from the seeds used while designing the system (1-7).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import river
import xgboost

from sentinel import __version__
from sentinel.drift.monitor import DetectorConfig, DriftMonitor, SignalMonitor, SignalSpec
from sentinel.evaluation.drift_eval import detection_quality, recovery, rolling_pr_auc
from sentinel.evaluation.metrics import (
    calibration_curve,
    confusion,
    evaluate,
    pr_auc,
    pr_curve,
)
from sentinel.evaluation.prequential import (
    enforce_capacity,
    prepare,
    run_prequential,
    warm_batch,
)
from sentinel.features.engine import FEATURE_VERSION
from sentinel.feedback.scheduler import LabelDelay
from sentinel.inference.strategies import (
    HybridOptions,
    HybridStrategy,
    OnlineStrategy,
    PeriodicRetrainStrategy,
    StaticStrategy,
)
from sentinel.models.batch.baselines import train_baseline
from sentinel.models.batch.xgb import train_batch_model
from sentinel.risk.decision import CostModel
from sentinel.simulation.generator import GENERATOR_VERSION, SCENARIOS, StreamConfig

COST = CostModel()
INTENSITY = 0.8
PROFILES = {
    "quick": {"n": 16_000, "seeds": [101, 102]},
    "research": {"n": 40_000, "seeds": [101, 102, 103, 104, 105]},
}
EXPERIMENTS = {
    "E1": "Static Logistic Regression",
    "E2": "Static Random Forest",
    "E3": "Static XGBoost",
    "E4": "Periodically retrained XGBoost",
    "E5": "Online Logistic Regression",
    "E6": "Hoeffding Tree",
    "E7": "Adaptive Random Forest",
    "E8": "Drift-aware hybrid SentiNel",
}
ABLATIONS = {
    "full": {},
    "no_online_learning": {"online": False},
    "no_drift_detection": {"detect": False},
    "no_retraining": {"retrain": False},
    "no_imbalance_handling": {"imbalance": False},
    "no_threshold_adaptation": {"adapt_threshold": False},
    "no_calibration": {"calibrate": False},
}


def build(key: str, ps, seed: int):
    w = warm_batch(ps)
    if key in ("E1", "E2"):
        kind = {"E1": "logistic", "E2": "random_forest"}[key]
        model = train_baseline(kind, w.X, w.y, w.amount, seed=seed)
        return StaticStrategy(key, model, model.policy)
    if key == "E3":
        model = train_batch_model(w.X, w.y, w.amount, seed=seed, version="static")
        return StaticStrategy(key, model, model.policy)
    if key == "E4":
        return PeriodicRetrainStrategy(key, seed=seed)
    if key in ("E5", "E6", "E7"):
        kind = {"E5": "logistic", "E6": "hoeffding", "E7": "arf"}[key]
        return OnlineStrategy(key, kind, seed=seed)
    return HybridStrategy(name=key, seed=seed, unlabelled_monitoring=False)


def score(r, onset: int) -> dict:
    """``onset`` is relative to the evaluation period."""
    d = enforce_capacity(r.decision, COST.review_capacity)
    post = slice(onset, None)
    out = {
        **evaluate(r.y, r.p, d > 0),
        "pr_auc_pre": pr_auc(r.y[:onset], r.p[:onset]),
        "pr_auc_post": pr_auc(r.y[post], r.p[post]),
        **COST.breakdown(r.y, r.amount, d),
        "cost_post": COST.breakdown(r.y[post], r.amount[post], d[post])["total_cost"],
        "cost_no_system": COST.do_nothing(r.y, r.amount),
        "reviews": int((d == 1).sum()),
        "score_us_per_tx": 1e6 * r.seconds / len(r.y),
        "learn_seconds": r.learn_seconds,
    }
    out["recovery"] = recovery(r.y, r.p, onset)
    return out


def cell(task: tuple) -> dict:
    """One (scenario, seed, delay) cell; returns metrics for every requested strategy."""
    n, scenario, seed, delay_hours, keys, curves = task
    ps = prepare(StreamConfig(n, seed=seed, scenario=scenario, intensity=INTENSITY), LabelDelay(delay_hours))
    truth = ps.stream.truth
    onsets = [i - ps.start for i in truth.onset_indices]
    onset = onsets[0] if onsets else int(0.55 * n) - ps.start
    out = {"scenario": scenario, "seed": seed, "delay": delay_hours, "results": {}, "curves": {}}
    for key in keys:
        if key in ABLATIONS:
            strategy = HybridStrategy(
                name=key, seed=seed, options=HybridOptions(**ABLATIONS[key]), unlabelled_monitoring=False
            )
        else:
            strategy = build(key, ps, seed)
        r = run_prequential(ps, strategy)
        res = score(r, onset)
        if isinstance(strategy, HybridStrategy):
            res["retrains"], res["promotions"] = strategy.retrains, strategy.promotions
            res["rejections"] = strategy.rejections
            if truth.is_concept_drift or scenario == "none":
                alarms = [
                    e.sample - ps.start for e in strategy.monitor.events
                    if e.kind in ("suspected_concept_drift", "performance_degradation")
                ]  # fmt: skip
                res["detection"] = detection_quality(alarms, onsets, 0, len(r.y))
            if curves:
                out["events"] = [e.to_dict() for e in strategy.monitor.events]
                out["log"] = strategy.log
        elif isinstance(strategy, PeriodicRetrainStrategy):
            res["retrains"] = res["promotions"] = strategy.retrains
        out["results"][key] = res
        if curves:
            ends, values = rolling_pr_auc(r.y, r.p, min(2_500, n // 8))
            d = enforce_capacity(r.decision, COST.review_capacity)
            cost_by_tx = np.array([
                COST.breakdown(r.y[a : a + 500], r.amount[a : a + 500], d[a : a + 500])["total_cost"]
                for a in range(0, len(r.y), 500)
            ])  # fmt: skip
            out["curves"][key] = {
                "x": (ends + ps.start).tolist(),
                "rolling_pr_auc": [None if np.isnan(v) else round(float(v), 4) for v in values],
                "cumulative_cost": np.round(np.cumsum(cost_by_tx), 1).tolist(),
                "pr": pr_curve(r.y[onset:], r.p[onset:], 60),
                "calibration": calibration_curve(r.y, r.p),
                "confusion": confusion(r.y, d > 0),
            }
    out["onsets"] = truth.onset_indices
    out["start"], out["n"] = ps.start, n
    return out


def detector_cell(task: tuple) -> dict:
    """Run each detector alone on the label-dependent signals of a frozen model."""
    n, scenario, seed = task
    ps = prepare(StreamConfig(n, seed=seed, scenario=scenario, intensity=INTENSITY), LabelDelay(6))
    w = warm_batch(ps)
    model = train_batch_model(w.X, w.y, w.amount, seed=seed)
    p, thr = model.predict(ps.X), model.policy.review_threshold
    order = np.argsort(ps.label_ts, kind="stable")
    order = order[order >= ps.start]
    # When a label arrives, this many transactions have already been scored.
    position = np.searchsorted(ps.ts, ps.label_ts)
    onsets = ps.stream.truth.onset_indices if scenario != "none" else []
    out = {"scenario": scenario, "seed": seed, "detectors": {}}
    # Raw river detectors on the miss rate, and the same detectors behind the confirmation gate.
    for name in ("adwin", "page_hinkley", "kswin"):
        for confirmed in (False, True):
            spec = SignalSpec("fraud_miss", 80, 25, one_sided=True, min_shift=0.25, kswin=True)
            mon = SignalMonitor(spec, DetectorConfig(detectors=(name,)))
            tail = int(len(w.y) * 0.75)
            mon.seed_reference(
                (p[: ps.start][-(len(w.y) - tail) :] < thr)[
                    ps.y[: ps.start][-(len(w.y) - tail) :] == 1
                ].astype(float)
            )
            alarms = []
            for i in order[ps.y[order] == 1]:
                before = mon.raw_alarms
                hit = mon.update(float(p[i] < thr))
                if (hit is not None) if confirmed else mon.raw_alarms > before:
                    alarms.append(int(min(position[i], n)))
            q = detection_quality(alarms, onsets, ps.start, n)
            out["detectors"][f"{name}{'+confirm' if confirmed else ''}"] = q
    monitor = DriftMonitor()
    monitor.seed(w.y[tail:], model.predict(w.X[tail:]), thr)
    for i in order:
        monitor.observe_label(int(ps.y[i]), float(p[i]), thr, float(ps.label_ts[i]), int(min(position[i], n)))
    for name, signals in {
        "fraud_miss (all)": {"fraud_miss"},
        "sentinel (combined)": {"fraud_miss", "pr_auc", "false_alarm"},
    }.items():
        alarms = [e.sample for e in monitor.events if e.signal in signals]
        out["detectors"][name] = detection_quality(alarms, onsets, ps.start, n)
    return out


def aggregate(cells: list[dict], by: str = "scenario") -> dict:
    """Mean and standard deviation over seeds, plus paired differences against E3 and E4."""
    grouped: dict = defaultdict(lambda: defaultdict(list))
    for c in cells:
        for key, res in c["results"].items():
            grouped[str(c[by])][key].append((c["seed"], res))
    table: dict = {}
    for group, keys in grouped.items():
        table[group] = {}
        for key, rows in keys.items():
            row = {}
            for m, v in rows[0][1].items():
                if isinstance(v, (int, float)):
                    values = np.array([r[m] for _, r in rows], float)
                    row[m] = {"mean": round(float(values.mean()), 5), "std": round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 5)}  # fmt: skip
            rec = [r["recovery"] for _, r in rows]
            times = [x["recovery"] for x in rec if x.get("recovery") is not None]
            row["recovery"] = {
                "seeds": len(rec),
                "degraded": sum(bool(x.get("degraded")) for x in rec),
                "recovered": sum(bool(x.get("degraded") and x["recovered"]) for x in rec),
                "mean_transactions": round(float(np.mean(times)), 0) if times else None,
                "mean_trough": round(float(np.mean([x["trough"] for x in rec if x.get("trough") is not None] or [np.nan])), 4),
            }  # fmt: skip
            det = [r["detection"] for _, r in rows if "detection" in r]
            if det:
                row["detection"] = merge_detection(det)
            table[group][key] = row
        for ref in ("E3", "E4", "full"):
            if ref not in keys:
                continue
            base = dict(keys[ref])
            for key, rows in keys.items():
                for m in ("pr_auc_post", "total_cost"):
                    d = [r[m] - base[s][m] for s, r in rows]
                    table[group][key][f"{m}_vs_{ref}"] = {
                        "mean": round(float(np.mean(d)), 4),
                        "better_seeds": int(sum(x > 0 if m == "pr_auc_post" else x < 0 for x in d)),
                        "seeds": len(d),
                    }
    return table


def merge_detection(rows: list[dict]) -> dict:
    delays = [r["mean_delay"] for r in rows if r["mean_delay"] is not None]
    return {
        "onsets": sum(r["onsets"] for r in rows),
        "detected": sum(r["detected"] for r in rows),
        "missed": sum(r["missed"] for r in rows),
        "mean_delay": round(float(np.mean(delays)), 0) if delays else None,
        "false_alarms_per_10k": round(float(np.mean([r["false_alarms_per_10k"] for r in rows])), 3),
    }


def run(profile: str, part: str, workers: int) -> dict:
    cfg = PROFILES[profile]
    n, seeds = cfg["n"], cfg["seeds"]
    keys = list(EXPERIMENTS)
    t0 = time.time()
    out: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        if part in ("main", "all"):
            cells = list(ex.map(cell, [(n, s, k, 6, keys, k == seeds[0]) for k in seeds for s in SCENARIOS]))
            out["scenarios"] = aggregate(cells)
            out["traces"] = {
                c["scenario"]: {k: c[k] for k in ("curves", "events", "log", "onsets", "start", "n", "seed") if k in c}
                for c in cells if c["seed"] == seeds[0]
            }  # fmt: skip
        if part in ("delay", "all"):
            tasks = [
                (n, "sudden", k, h, ["E3", "E4", "E5", "E7", "E8"], False) for h in (0, 24, 48) for k in seeds
            ]
            out["label_delay"] = aggregate(list(ex.map(cell, tasks)), by="delay")
        if part in ("ablation", "all"):
            tasks = [
                (n, s, k, 6, list(ABLATIONS), False)
                for s in ("none", "sudden", "incremental", "recurring")
                for k in seeds
            ]
            out["ablation"] = aggregate(list(ex.map(cell, tasks)))
        if part in ("detectors", "all"):
            rows = list(
                ex.map(
                    detector_cell,
                    [
                        (n, s, k)
                        for s in ("none", "sudden", "gradual", "incremental", "recurring")
                        for k in seeds
                    ],
                )
            )
            table: dict = defaultdict(dict)
            for s in {r["scenario"] for r in rows}:
                for d in rows[0]["detectors"]:
                    table[s][d] = merge_detection([r["detectors"][d] for r in rows if r["scenario"] == s])
            out["detectors"] = dict(table)
    out["meta"] = {
        "profile": profile, "transactions": n, "seeds": seeds, "intensity": INTENSITY,
        "base_label_delay_hours": 6, "generator": GENERATOR_VERSION, "features": FEATURE_VERSION,
        "sentinel": __version__, "river": river.__version__, "xgboost": xgboost.__version__,
        "python": platform.python_version(), "experiments": EXPERIMENTS,
        "cost_model": COST.__dict__, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data": "simulated", "wall_seconds": {part: round(time.time() - t0, 1)},
        "peak_rss_mb": round(max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) / 1024, 1),
    }  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--part", choices=["all", "main", "delay", "ablation", "detectors"], default="all")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=Path("reports/benchmark"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = run(a.profile, a.part, a.workers)
    path = a.out / f"{a.profile}.json"
    if a.part != "all" and path.exists():  # merge separately executed parts
        old = json.loads(path.read_text())
        if old["meta"]["seeds"] == result["meta"]["seeds"] and old["meta"]["sentinel"] == __version__:
            result["meta"]["wall_seconds"] = {**old["meta"]["wall_seconds"], **result["meta"]["wall_seconds"]}
            result = {**old, **result}
    path.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False, default=float))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB) in {result['meta']['wall_seconds']}")


if __name__ == "__main__":
    main()
