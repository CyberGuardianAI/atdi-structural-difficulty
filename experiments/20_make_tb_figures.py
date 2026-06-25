#!/usr/bin/env python
"""Regenerate fig_monotonicity.png and fig_subset.png WITH Terminal-Bench (third
dense axis) and write them into the Overleaf project's figures/ folder."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9,
})

R = Path("results/revision")
OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

C_SWE, C_DOJO, C_TB = "#2c6fbb", "#3b9c6e", "#c0392b"


def fig_monotonicity():
    mono = pd.read_csv(R / "B_capability_monotonicity_per_model.csv")
    swe = mono[mono.benchmark == "swebench_verified"]["spearman_atdi_vs_failure"].dropna().values
    dojo = mono[mono.benchmark == "agentdojo"]["spearman_atdi_vs_failure"].dropna().values
    tb = pd.read_csv(R / "TB_capability_monotonicity.csv")["rho"].dropna().values

    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    bins = np.linspace(-0.6, 0.7, 27)
    for vals, c, lab in [(swe, C_SWE, f"SWE-bench (code), $\\bar\\rho$=+{swe.mean():.2f}, {100*(swe>0).mean():.0f}% >0"),
                         (dojo, C_DOJO, f"AgentDojo (safety), $\\bar\\rho$=+{dojo.mean():.2f}, {100*(dojo>0).mean():.0f}% >0"),
                         (tb, C_TB, f"Terminal-Bench (terminal/OS), $\\bar\\rho$={tb.mean():.2f}, {100*(tb>0).mean():.0f}% >0")]:
        ax.hist(vals, bins=bins, alpha=0.55, color=c, edgecolor="white", linewidth=0.3, label=lab)
        ax.axvline(vals.mean(), color=c, lw=1.6, ls="--")
    ax.axvline(0, color="#333", lw=1.2)
    ax.text(0.01, ax.get_ylim()[1]*0.96, "no ordering", fontsize=7, color="#333", va="top")
    ax.set_xlabel("Per-run Spearman( structural difficulty , failure )")
    ax.set_ylabel("Number of model runs")
    ax.set_title("Capability monotonicity is regime-dependent: present on code & safety, absent on terminal",
                 fontsize=8.4, pad=8)
    ax.legend(fontsize=7.3, loc="upper right", frameon=False)
    plt.tight_layout(); fig.savefig(OUT / "fig_monotonicity.png", dpi=300, bbox_inches="tight"); plt.close()
    print("wrote fig_monotonicity.png")


def _curve(df, methods):
    """best value across the given method prefixes, per k."""
    ks = sorted(df.k.unique())
    out = []
    for k in ks:
        sub = df[df.k == k]
        v = sub[sub.method.isin(methods)]["spearman_mean"]
        out.append(v.max() if len(v) else np.nan)
    return ks, out


def fig_subset():
    cs = pd.read_csv(R / "C_subset_summary.csv")
    tb = pd.read_csv(R / "TB_subset_summary.csv").assign(benchmark="terminalbench")
    panels = [("swebench_verified", "SWE-bench (code)", cs[cs.benchmark == "swebench_verified"]),
              ("agentdojo", "AgentDojo (tool-safety)", cs[cs.benchmark == "agentdojo"]),
              ("terminalbench", "Terminal-Bench (terminal/OS)", tb)]
    atdi_methods = ["atdi_top_hard", "atdi_top_easy", "atdi_median", "atdi_stratified"]
    comp_methods = ["anchor_points", "irt_difficulty"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
    for ax, (bk, title, df) in zip(axes, panels):
        for methods, c, mk, lab in [(["random"], "#888", "o", "Random"),
                                    (atdi_methods, C_SWE, "s", "Best ATDI"),
                                    (comp_methods, C_TB, "^", "Best compression (Anchor/IRT)")]:
            ks, v = _curve(df, methods)
            ax.plot(ks, v, marker=mk, color=c, lw=1.5, ms=4, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(sorted(df.k.unique()))
        ax.set_xticklabels([str(k) for k in sorted(df.k.unique())])
        ax.set_title(title, fontsize=8.2); ax.set_xlabel("Subset size $k$")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Leaderboard rank fidelity (Spearman)")
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle("Structure-aware subsets never beat random or outcome-based compression (three dense axes)",
                 fontsize=8.6, y=1.02)
    plt.tight_layout(); fig.savefig(OUT / "fig_subset.png", dpi=300, bbox_inches="tight"); plt.close()
    print("wrote fig_subset.png")


if __name__ == "__main__":
    fig_monotonicity()
    fig_subset()
