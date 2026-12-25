"""Evidently reports on a simulated stream (batch only; too heavy for the 512 MB API).

python -m experiments.drift_report --scenario sudden --out reports/evidently
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset

from sentinel.evaluation.prequential import prepare
from sentinel.features.engine import FEATURE_NAMES
from sentinel.feedback.scheduler import LabelDelay
from sentinel.models.batch.xgb import BatchModel
from sentinel.simulation.generator import SCENARIOS, StreamConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=SCENARIOS, default="sudden")
    ap.add_argument("--n", type=int, default=24_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("reports/evidently"))
    a = ap.parse_args()
    ps = prepare(StreamConfig(a.n, seed=a.seed, scenario=a.scenario, intensity=0.8), LabelDelay(6))
    registry = json.loads(Path("artifacts/champion/registry.json").read_text())["models"]
    uri = next(r["artifact_uri"] for r in registry.values() if r["state"] == "champion")
    model = BatchModel.from_bytes((Path("artifacts/champion") / uri).read_bytes())
    df = pd.DataFrame(ps.X, columns=list(FEATURE_NAMES)).drop(columns=["history_log", "is_weekend"])
    df["probability"], df["fraud"] = model.predict(ps.X), ps.y
    df["prediction"] = (df["probability"] > model.policy.review_threshold).astype(int)
    features = [c for c in df.columns if c not in ("fraud", "prediction")]
    schema = DataDefinition(
        numerical_columns=features,
        classification=[
            BinaryClassification(target="fraud", prediction_labels="prediction", prediction_probas=None)
        ],
    )
    cut = 3 * a.n // 8  # both windows lie on one side of the (hidden) onset, after the cold start
    reference = Dataset.from_pandas(df[a.n // 8 : cut], data_definition=schema)
    current = Dataset.from_pandas(df[-(cut - a.n // 8) :], data_definition=schema)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, presets in {
        "data_and_prediction_drift": [DataDriftPreset(columns=features)],
        "data_quality": [DataSummaryPreset()],
        "performance": [ClassificationPreset()],
    }.items():
        result = Report(presets).run(current, reference)
        result.save_html(str(a.out / f"{a.scenario}_{name}.html"))
        summary = json.loads(result.json())["metrics"]
        print(name, [(m.get("metric_name") or m.get("metric_id"), m["value"]) for m in summary[:4]])


if __name__ == "__main__":
    main()
