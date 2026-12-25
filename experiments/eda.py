"""Exploratory analysis shared by the notebook and the reports."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentinel.evaluation.metrics import roc_auc
from sentinel.features.engine import FEATURE_NAMES, FeatureEngine
from sentinel.simulation.generator import CATEGORIES, StreamConfig, generate_stream

TEAL, VIOLET, ORANGE, BLUE, GREY = "#0D9488", "#6D5BD0", "#D9571E", "#2A78D6", "#64748B"
STYLE = {
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E2E8F0", "axes.axisbelow": True,
    "axes.edgecolor": "#94A3B8", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
}  # fmt: skip


def load_simulated(
    n: int = 60_000, seed: int = 7, scenario: str = "none", **kw
) -> tuple[pd.DataFrame, object]:
    """Raw transactions, point-in-time features and labels in one table."""
    stream = generate_stream(StreamConfig(n, seed=seed, scenario=scenario, **kw))
    engine, rows, X = FeatureEngine(), [], np.zeros((n, len(FEATURE_NAMES)))
    for i in range(n):
        tx = stream.record(i)
        X[i] = engine.process(tx)
        engine.observe_label(tx["merchant_id"], int(stream.labels[i]))
        rows.append(tx)
    df = pd.DataFrame(rows).join(pd.DataFrame(X, columns=list(FEATURE_NAMES)).drop(columns="is_online"))
    df["fraud"] = stream.labels
    df["time"] = pd.to_datetime(df["timestamp"], unit="s")
    return df, stream


def overview(df: pd.DataFrame, label: str = "fraud") -> pd.Series:
    return pd.Series({
        "transactions": len(df), "frauds": int(df[label].sum()), "fraud share": round(df[label].mean(), 5),
        "legitimate per fraud": round((1 - df[label].mean()) / df[label].mean(), 1),
        "missing values": int(df.isna().sum().sum()), "duplicate rows": int(df.duplicated().sum()),
    })  # fmt: skip


def separation(df: pd.DataFrame, columns: list[str], label: str = "fraud") -> pd.Series:
    """Single-feature ROC-AUC, folded to 0.5-1. A value near 1 would suggest leakage."""
    y = df[label].to_numpy()
    s = pd.Series({c: roc_auc(y, df[c].to_numpy(float)) for c in columns})
    return s.where(s >= 0.5, 1 - s).sort_values(ascending=False).round(3)


def stability(df: pd.DataFrame, columns: list[str], split: float = 0.5, label: str = "fraud") -> pd.DataFrame:
    """How well each feature separates fraud before and after a point in time."""
    k = int(len(df) * split)
    out = pd.DataFrame(
        {"before": separation(df[:k], columns, label), "after": separation(df[k:], columns, label)}
    )
    out["change"] = (out["after"] - out["before"]).round(3)
    return out.sort_values("change")


def plot_amounts(df, ax, label="fraud", amount="amount"):
    bins = np.geomspace(max(df[amount].min(), 0.5), df[amount].max(), 45)
    for v, name, color in ((0, "Legitimate", BLUE), (1, "Fraud", ORANGE)):
        x = df.loc[df[label] == v, amount]
        ax.hist(x, bins, weights=np.full(len(x), 1 / len(x)), histtype="step", lw=2, color=color, label=name)
    ax.set(xscale="log", title="Amounts overlap", xlabel="Amount", ylabel="Share of class")
    ax.legend()


def plot_hours(df, ax):
    by = df.groupby(df["time"].dt.hour)["fraud"].agg(["mean", "size"])
    ax.bar(by.index, by["mean"] * 100, color=ORANGE, width=0.75)
    ax.set(title="Fraud share by hour", xlabel="Hour (UTC)", ylabel="Fraud, %")
    ax.grid(axis="x", visible=False)


def plot_categories(df, ax):
    rate = df.groupby("merchant_category")["fraud"].mean().reindex(CATEGORIES).sort_values() * 100
    ax.barh([c.replace("_", " ") for c in rate.index], rate, color=TEAL, height=0.65)
    ax.set(title="Fraud share by category", xlabel="Fraud, %")
    ax.grid(axis="y", visible=False)


def plot_correlations(df, columns, ax):
    c = df[columns].corr(method="spearman")
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(columns)), columns, fontsize=7)
    ax.grid(False)
    ax.set_title("Spearman correlation")
    plt.colorbar(im, ax=ax, shrink=0.75)
    return c


def plot_drift(df, stream, ax, feature, window=6_000):
    """Mean of one feature for fraud and for legitimate payments over time."""
    for v, name, color in ((0, "Legitimate", BLUE), (1, "Fraud", ORANGE)):
        x = df.loc[df["fraud"] == v, feature]
        g = x.groupby(x.index // window).mean()
        ax.plot(g.index * window + window / 2, g, color=color, lw=2, marker="o", ms=4, label=name)
    for k in stream.truth.onset_indices:
        ax.axvline(k, color=GREY, ls="--", lw=1.2)
    ax.set(title=feature, xlabel="Transactions")
