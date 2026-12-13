"""Training-only summaries for UCI Adult."""

import json

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory


def explore(train, out):
    """Write missingness, class balance and income rates by weekly work hours."""
    groups = pd.cut(
        train["hours-per-week"],
        bins=[0, 29, 39, 40, 49, 59, 99],
        labels=["1–29", "30–39", "40", "41–49", "50–59", "60–99"],
    )
    summary = (
        train.groupby(groups, observed=True)["income"]
        .agg(rows="size", positive_rows="sum", positive_rate="mean")
    )
    if summary["rows"].sum() != len(train):
        raise ValueError("Expected all Adult weekly hours to be between 1 and 99.")

    positive_rate = float(train["income"].mean())
    profile = {
        "rows": len(train),
        "class_counts": train["income"].value_counts().sort_index().to_dict(),
        "positive_rate": positive_rate,
        "missing_counts": train.isna().sum().to_dict(),
        "hours_groups": summary.to_dict(orient="index"),
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    plot_hours(summary, positive_rate, out / "income_by_hours.png")


def plot_hours(summary, positive_rate, path):
    ink, muted, accent = "#122C42", "#486077", "#007568"
    fig = Figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_axes([0.15, 0.23, 0.69, 0.55])
    fig.text(0.055, 0.91, "Income by weekly work hours", fontsize=22,
             color=ink, weight="bold")
    fig.text(0.055, 0.84, f"Share earning over $50,000 per year   •   "
             f"Training average {positive_rate:.1%} (dashed line)", fontsize=12, color=muted)
    fig.text(0.055, 0.798, "HOURS", weight="bold", color=muted, fontsize=9)
    fig.text(0.935, 0.798, "ROWS", ha="right", weight="bold", color=muted, fontsize=9)

    rates = summary["positive_rate"]
    bars = ax.barh(summary.index.astype(str), rates, height=0.58, color=accent)
    ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in rates],
                 padding=7, color=ink, fontsize=11, weight="bold",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    label_coords = blended_transform_factory(fig.transFigure, ax.transData)
    for y, count in enumerate(summary["rows"]):
        ax.text(0.935, y, f"{count:,}", va="center", ha="right", fontsize=11,
                transform=label_coords, color=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.6, rates.max() + 0.1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=10, colors=muted, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3EBEF")
    ax.axvline(positive_rate, color=ink, linestyle="--", linewidth=1.4)
    fig.text(0.055, 0.083, f"UCI Adult   /   1994 Census   /   {summary['rows'].sum():,} "
             "training records   /   Unweighted shares", color=muted, fontsize=10)
    fig.savefig(path, dpi=160)
