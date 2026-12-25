"""Write the result tables in README and docs from the committed report files.

python -m experiments.report_tables          update every table between its markers
python -m experiments.report_tables --check  fail if a table no longer matches the data
"""

import json
import re
import sys
from pathlib import Path

SCENARIOS = {"none": "No drift", "sudden": "Sudden", "gradual": "Gradual", "incremental": "Incremental",
             "recurring": "Recurring", "prior": "Changing fraud rate", "covariate": "Covariate only"}  # fmt: skip
VARIANTS = {"full": "Complete system", "no_online_learning": "No online learning", "no_drift_detection": "No drift detection (schedule only)",
            "no_retraining": "No retraining", "no_imbalance_handling": "No imbalance handling", "no_threshold_adaptation": "Fixed thresholds",
            "no_calibration": "No calibration"}  # fmt: skip
DETECTORS = {"adwin": "ADWIN", "adwin+confirm": "ADWIN + confirmation", "page_hinkley": "Page-Hinkley",
             "page_hinkley+confirm": "Page-Hinkley + confirmation", "kswin": "KSWIN", "kswin+confirm": "KSWIN + confirmation",
             "sentinel (combined)": "SentiNel (all labelled signals)"}  # fmt: skip


def table(head: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(head) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, align, *rows])


def best(values: list[float], high: bool, fmt) -> list[str]:
    top = (max if high else min)(values)
    return [f"**{fmt(v)}**" if fmt(v) == fmt(top) else fmt(v) for v in values]


def f3(v):
    return f"{v:.3f}"


def usd(v):
    return f"${v:,.0f}"


def by_scenario(d, metric, models, high, fmt):
    names = d["meta"]["experiments"]
    rows = [
        [t, *best([d["scenarios"][s][m][metric]["mean"] for m in models], high, fmt)]
        for s, t in SCENARIOS.items()
    ]
    return table(["Scenario", *(f"{m} {names[m]}" for m in models)], rows)


def spread(d, metric, fmt):
    names, rows = d["meta"]["experiments"], []
    for m in names:
        cells = [d["scenarios"][s][m][metric] for s in ("sudden", "gradual", "incremental", "recurring")]
        rows.append([f"{m} {names[m]}", *(f"{fmt(c['mean'])} ± {fmt(c['std'])}" for c in cells)])
    return table(["System", "Sudden", "Gradual", "Incremental", "Recurring"], rows)


def recovery(d):
    rows = []
    for s in ("sudden", "gradual", "incremental", "recurring"):
        c = d["scenarios"][s]["E8"]
        e, r = c["detection"], c["recovery"]
        rows.append([SCENARIOS[s], f"{e['detected']} of {e['onsets']}", f"{e['mean_delay']:,.0f}", f"{e['false_alarms_per_10k']:.2f}",
                     f"{r['recovered']} of {r['degraded']}", f"{r['mean_transactions']:,.0f}",
                     f"{c['retrains']['mean']:.1f}", f"{c['promotions']['mean']:.1f}"])  # fmt: skip
    return table(["Scenario", "Onsets detected", "Mean delay", "False alarms / 10,000", "Runs recovered", "Mean recovery",
                  "Challengers", "Promoted"], rows)  # fmt: skip


def delay(d):
    models = list(d["label_delay"]["0"])
    rows = [
        [f"{h} h", *best([d["label_delay"][h][m]["pr_auc_post"]["mean"] for m in models], True, f3)]
        for h in d["label_delay"]
    ]
    return table(["Mean label delay", *(d["meta"]["experiments"][m] for m in models)], rows)


def ablation(d):
    rows = []
    for k, t in VARIANTS.items():
        c = [d["ablation"][s][k] for s in ("sudden", "incremental", "recurring", "none")]
        rows.append([t, *(f3(x["pr_auc_post"]["mean"]) + " / " + usd(x["total_cost"]["mean"]) for x in c)])
    return table(
        ["PR-AUC after drift / simulated cost", "Sudden", "Incremental", "Recurring", "No drift"], rows
    )


def detectors(d):
    rows = []
    for k, t in DETECTORS.items():
        r = [t]
        for s in ("sudden", "gradual", "incremental", "recurring"):
            c = d["detectors"][s][k]
            r.append(
                f"{c['detected']}/{c['onsets']}, {c['mean_delay']:,.0f}"
                if c["detected"]
                else f"0/{c['onsets']}"
            )
        r.append(f"{d['detectors']['none'][k]['false_alarms_per_10k']:.2f}")
        rows.append(r)
    return table(
        ["Detector", "Sudden", "Gradual", "Incremental", "Recurring", "False alarms / 10,000 without drift"],
        rows,
    )


def candidates(t):
    rows = []
    for name, m in sorted(t["models"].items(), key=lambda kv: -kv[1]["test"]["pr_auc"]):
        x, lat = m["test"], m["latency"]
        rows.append([name + (" (selected)" if name == t["selected"] else ""), f3(x["pr_auc"]), f3(x["roc_auc"]), f3(x["recall_at_1pct_fpr"]),
                     f3(x["precision"]), f3(x["recall"]), f3(x["mcc"]), usd(x["total_cost"]), f"{lat['p50_ms']:.2f} / {lat['p95_ms']:.2f}"])  # fmt: skip
    return table(
        [
            "Model",
            "PR-AUC",
            "ROC-AUC",
            "Recall at 1% FPR",
            "Precision",
            "Recall",
            "MCC",
            "Simulated cost",
            "Latency P50 / P95, ms",
        ],
        rows,
    )


def ulb(u):
    rows = [
        [n, f3(m["pr_auc"]), f3(m["roc_auc"]), f3(m["recall_at_0.1pct_fpr"]), f"{m['seconds']:.1f}"]
        for n, m in u["models"].items()
    ]
    return table(["Model", "PR-AUC", "ROC-AUC", "Recall at 0.1% FPR", "Seconds"], rows)


def main() -> None:
    d, t, u = (
        json.loads(Path(p).read_text())
        for p in ("reports/benchmark/research.json", "reports/training.json", "reports/ulb.json")
    )
    main_models = ["E3", "E4", "E5", "E7", "E8"]
    tables = {
        "pr_auc_post": by_scenario(d, "pr_auc_post", main_models, True, f3), "cost": by_scenario(d, "total_cost", main_models, False, usd),
        "pr_auc_all": spread(d, "pr_auc_post", f3), "cost_all": spread(d, "total_cost", usd),
        "recall_all": spread(d, "recall_at_1pct_fpr", f3), "recovery": recovery(d), "delay": delay(d), "ablation": ablation(d),
        "detectors": detectors(d), "candidates": candidates(t), "ulb": ulb(u),
    }  # fmt: skip
    stale = []
    for path in [Path("README.md"), *Path("docs").glob("*.md")]:
        old = path.read_text()
        new = re.sub(
            r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)",
            lambda m: m[1] + tables[m[2]] + "\n" + m[3],
            old,
            flags=re.S,
        )
        if new != old:
            stale.append(str(path))
            if "--check" not in sys.argv:
                path.write_text(new)
    print("changed:", ", ".join(stale) or "nothing")
    if stale and "--check" in sys.argv:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
