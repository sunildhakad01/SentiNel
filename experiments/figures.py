"""Draw the report figures from the committed benchmark file: python -m experiments.figures"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.eda import BLUE, GREY, ORANGE, STYLE, TEAL, VIOLET

OUT = Path("reports/figures")
MODELS = {"E3": ("Frozen XGBoost", VIOLET), "E4": ("Periodic retraining", ORANGE), "E5": ("Online logistic regression", BLUE), "E8": ("SentiNel", TEAL)}  # fmt: skip
CONCEPT = {"sudden": "Sudden", "gradual": "Gradual", "incremental": "Incremental", "recurring": "Recurring"}
ABLATION = {"full": "Complete system", "no_online_learning": "No online learning", "no_drift_detection": "No drift detection", "no_retraining": "No retraining",
            "no_imbalance_handling": "No imbalance handling", "no_threshold_adaptation": "Fixed thresholds", "no_calibration": "No calibration"}  # fmt: skip


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(STYLE)
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path("reports/benchmark/research.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharey=True, layout="constrained")
    for ax, (s, title) in zip(axes.flat, CONCEPT.items(), strict=True):
        t = d["traces"][s]
        for k, (name, color) in MODELS.items():
            y = [np.nan if v is None else v for v in t["curves"][k]["rolling_pr_auc"]]
            ax.plot(
                t["curves"][k]["x"],
                y,
                color=color,
                lw=2 if k in ("E3", "E8") else 1.3,
                ls="--" if k == "E3" else "-",
                label=name,
            )
        for i, o in enumerate(t["onsets"]):
            ax.axvline(
                o, color=GREY, ls=":", lw=1.5, label="Drift (hidden from all systems)" if i == 0 else None
            )
        ax.set(title=title, ylim=(0, 1), ylabel="Rolling PR-AUC")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, "recovery")

    for metric, label, name in (
        ("pr_auc_post", "PR-AUC after drift", "pr_auc_after_drift"),
        ("total_cost", "Simulated cost, $1,000", "cost"),
    ):
        fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
        scale = 1000 if metric == "total_cost" else 1
        for j, (k, (n, color)) in enumerate(MODELS.items()):
            cell = [d["scenarios"][s][k][metric] for s in CONCEPT]
            ax.bar(np.arange(4) + (j - 1.5) * 0.2, [c["mean"] / scale for c in cell], 0.17, color=color, label=n,
                   yerr=[c["std"] / scale for c in cell], error_kw={"ecolor": GREY, "lw": 1})  # fmt: skip
        ax.set_xticks(range(4), CONCEPT.values())
        ax.set(ylabel=label, title=f"{label}, mean and standard deviation over 5 seeds")
        ax.grid(axis="x", visible=False)
        fig.legend(loc="outside lower center", ncol=4)
        save(fig, name)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout="constrained")
    for ax, s in zip(axes, ("sudden", "incremental", "recurring"), strict=True):
        cells = [d["ablation"][s][k]["pr_auc_post"] for k in ABLATION]
        ax.barh(list(ABLATION.values()), [c["mean"] for c in cells], 0.62, xerr=[c["std"] for c in cells],
                color=[TEAL] + ["#94A3B8"] * 6, error_kw={"ecolor": GREY, "lw": 1})  # fmt: skip
        ax.invert_yaxis()
        ax.set(title=CONCEPT[s], xlabel="PR-AUC after drift")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].invert_yaxis()
    save(fig, "ablation")


if __name__ == "__main__":
    main()
