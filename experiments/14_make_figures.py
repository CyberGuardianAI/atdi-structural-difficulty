#!/usr/bin/env python
"""Generate the two figures for the revised measurement paper.

fig_profiles.png    : difficulty-stratum composition per benchmark (structural
                      heterogeneity, RQ1).
fig_predictivity.png: the headline result -- how well static structure predicts
                      per-task failure, per benchmark, vs a random control.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "font.size": 9,
})

FIGS = Path("figures")
COV = "results/final_full_experiment_summary/six_benchmark_structural_coverage.csv"

LABELS = {"swebench_verified": "SWE-bench", "agentdojo": "AgentDojo",
          "workarena": "WorkArena", "webarena_verified": "WebArena",
          "assistantbench": "AssistantBench", "miniwob": "MiniWoB"}


def fig_profiles():
    c = pd.read_csv(COV)
    c["name"] = c["benchmark"].map(LABELS).fillna(c["benchmark"])
    c = c.sort_values("mean_atdi", ascending=True)
    strata = ["easy", "medium", "hard", "extreme"]
    # sequential single-hue (light->dark): grayscale- and colorblind-safe
    colors = ["#e3edf6", "#9cc0df", "#4b8cc2", "#1b4a6b"]
    frac = c[strata].div(c[strata].sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    left = pd.Series(0.0, index=c.index)
    for s, col in zip(strata, colors):
        ax.barh(c["name"], frac[s], left=left, color=col, label=s.capitalize(),
                edgecolor="white", linewidth=0.5)
        left = left + frac[s]
    for y, (_, row) in enumerate(c.iterrows()):
        ax.text(1.01, y, f"$\\bar s$={row['mean_atdi']:.0f}", va="center",
                ha="left", fontsize=7.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of tasks by structural-difficulty stratum")
    ax.legend(ncol=4, fontsize=7.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    plt.tight_layout()
    out = FIGS / "fig_profiles.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("wrote", out)


def fig_predictivity():
    # full ATDI (with bootstrap 95% CI) vs best available method vs random,
    # per outcome-labelled scope. Numbers: results/revision/bootstrap_auroc_ci.csv
    # and within-benchmark / web prediction tables.
    rows = [
        # scope,                   atdi, lo,   hi,    best, best_nm, random
        ("SWE-bench\n(code)",       0.640, 0.585, 0.690, 0.696, "ridge", 0.516),
        ("AgentDojo\n(security)",   0.682, 0.636, 0.725, 0.913, "text",  0.516),
        ("AgentDojo\n(user-only)",  0.554, 0.414, 0.685, 0.712, "RF",    0.504),
        ("Terminal-Bench\n(terminal/OS)", 0.583, 0.442, 0.715, 0.743, "text", 0.527),
        ("WorkArena\n(workflow)",   0.788, 0.706, 0.867, 0.868, "text",  0.530),
        ("WebArena\n(web nav.)",    0.525, 0.408, 0.650, 0.554, "text",  0.520),
        ("VisualWebArena\n(visual)",0.509, 0.430, 0.589, 0.705, "RF",    0.580),
    ]
    df = pd.DataFrame(rows, columns=["scope", "atdi", "lo", "hi", "best", "best_nm", "random"])
    x = list(range(len(df)))
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    w = 0.38
    err = [df["atdi"] - df["lo"], df["hi"] - df["atdi"]]
    ax.bar([i - w/2 for i in x], df["atdi"], w, yerr=err, capsize=3,
           error_kw=dict(lw=1.0, ecolor="#16324f"),
           label="Full ATDI (fixed index, 95% CI)",
           color="#2c6fbb", edgecolor="black", linewidth=0.4)
    ax.bar([i + w/2 for i in x], df["best"], w, label="Best method (supervised ceiling)",
           color="#cdd9e8", edgecolor="black", linewidth=0.4)
    ax.axhline(0.5, color="#888", lw=1.1, ls="--", label="Chance (0.5)")
    ax.text(len(df) - 0.45, 0.505, "chance", color="#666", fontsize=7, va="bottom", ha="right")
    # payload annotation on AgentDojo (security)
    ax.annotate("text drops to\n0.74 w/o payload", xy=(1 + w/2, 0.913), xytext=(1.55, 0.83),
                fontsize=6.6, color="#7a2f2f", ha="left",
                arrowprops=dict(arrowstyle="->", color="#7a2f2f", lw=0.8))
    ax.set_ylim(0.40, 0.99)
    ax.set_ylabel("Hard-task AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels(df["scope"], fontsize=7.0)
    ax.legend(ncol=3, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False)
    ax.set_title("Static structure predicts difficulty only where difficulty is structurally encoded",
                 fontsize=8.2, pad=24)
    plt.tight_layout()
    out = FIGS / "fig_predictivity.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("wrote", out)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_profiles()
    fig_predictivity()
