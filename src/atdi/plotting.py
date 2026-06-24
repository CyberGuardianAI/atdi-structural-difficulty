from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_difficulty_distribution(features: pd.DataFrame, out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    order = ["easy", "medium", "hard", "extreme"]
    tab = pd.crosstab(features["benchmark"], features["difficulty_bin"]).reindex(columns=order, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bottom = np.zeros(len(tab))
    for col in order:
        vals = tab[col].to_numpy()
        ax.bar(tab.index, vals, bottom=bottom, label=col)
        bottom += vals
    ax.set_ylabel("Number of tasks")
    ax.set_xlabel("Benchmark")
    ax.set_title("ATDI difficulty distribution")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def save_atdi_boxplot(features: pd.DataFrame, out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    benches = sorted(features["benchmark"].unique())
    data = [features.loc[features["benchmark"] == b, "atdi_score"].to_numpy() for b in benches]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.boxplot(data, labels=benches, showfliers=False)
    ax.set_ylabel("ATDI score")
    ax.set_title("Benchmark-level structural difficulty")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def save_baseline_bar(summary: pd.DataFrame, metric: str, out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df = summary.dropna(subset=[metric]).sort_values(metric, ascending=False)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(df["baseline"], df[metric])
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_title(f"Baseline comparison: {metric}")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def save_subset_fidelity(subsets: pd.DataFrame, out: str | Path, metric: str = "spearman_rank") -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if subsets.empty or metric not in subsets:
        return
    summary = subsets.groupby(["method", "subset_size"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for method, g in summary.groupby("method"):
        ax.plot(g["subset_size"], g[metric], marker="o", label=method)
    ax.set_xlabel("Subset size")
    ax.set_ylabel(metric)
    ax.set_title("Subset ranking fidelity")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
