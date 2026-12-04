#!/usr/bin/env python
"""Camera-ready data figures (Figures 2-4) with one typographic standard.

All text is typeset by pdfLaTeX in Times (mathptmx, Type 1 fonts, matching the
paper's newtx body font) at 8 pt for ticks/legends and 8.5 pt for panel titles; every figure
is sized for one AAAI column (3.33 in). Inputs are the released CSVs in
results/dtdi_reviewer_20261201; no statistic is recomputed except the
per-run histograms.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]
W = 3.33
NAMES = {"swebench": "SWE-bench", "swebench_verified": "SWE-bench Verified", "agentdojo": "AgentDojo",
         "terminalbench": "Terminal-Bench 2.0", "workarena": "WorkArena", "webarena": "WebArena",
         "webarena_verified": "WebArena-Verified", "visualwebarena": "VisualWebArena",
         "assistantbench": "AssistantBench", "miniwob": "MiniWoB++"}


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def profiles(res, out):
    d = pd.read_csv(res / "canonical_profile_primary.csv").set_index("benchmark")
    order = ["swebench_verified", "agentdojo", "workarena", "terminalbench", "webarena_verified",
             "assistantbench", "miniwob"]
    d = d.loc[order]
    shares = d[["easy", "medium", "hard", "extreme"]].div(d.n, axis=0)
    fig, ax = plt.subplots(figsize=(W, 1.85))
    y = np.arange(len(d))[::-1]
    left = np.zeros(len(d))
    for col, c in zip(shares.columns, SEQ):
        ax.barh(y, shares[col], left=left, color=c, height=0.66, edgecolor="white", lw=0.8,
                label=col.capitalize())
        left += shares[col].to_numpy()
    for yi, (b, row) in zip(y, d.iterrows()):
        ax.text(1.015, yi, rf"$\bar s$ = {row.mean_atdi:.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [NAMES[b] for b in d.index])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel("Share of canonical tasks per ATDI stratum")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
    fig.savefig(out / "fig_profiles_camera_ready.pdf")
    plt.close(fig)


def boundary(res, out):
    ci = pd.read_csv(res / "headline_bootstrap_intervals.csv")
    noise = pd.read_csv(res / "noise_ceiling.csv").set_index("scope")
    sc = pd.read_csv(res / "P0_scalar_directional_metrics.csv")
    sc = sc[sc.method.eq("full_atdi")].set_index("scope")
    order = ["swebench", "agentdojo", "terminalbench", "workarena", "webarena", "visualwebarena",
             "assistantbench"]
    labels = ["SWE-bench", "AgentDojo", "Terminal-Bench", "WorkArena$^\\dagger$",
              "WebArena$^\\dagger$", "VisualWebArena$^\\dagger$", "AssistantBench$^\\dagger$"]

    def get(study, mod, split):
        r = ci[(ci.study == study) & (ci.modality == mod) & (ci.split == split)]
        return (np.nan, np.nan, np.nan) if r.empty else tuple(r[["r2", "r2_lo", "r2_hi"]].iloc[0])

    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.25), gridspec_kw=dict(height_ratios=[1.55, 1]),
                               sharex=True)
    x = np.arange(len(order))
    series = [("structural", "random", BLUE, "Structural, random task split", "o"),
              ("structural", "cv_group", "#0e3d7e", "Structural, group held out", "s"),
              ("text", "random", ORANGE, "TF-IDF text, random task split", "D")]
    off = [-0.22, 0.0, 0.22]
    for (mod, split, col, lab, mk), dx in zip(series, off):
        v = np.array([get(s, mod, split) for s in order])
        ok = ~np.isnan(v[:, 0])
        a.errorbar(x[ok] + dx, v[ok, 0], yerr=[v[ok, 0] - v[ok, 1], v[ok, 2] - v[ok, 0]], fmt=mk,
                   ms=3.6, color=col, ecolor=col, elinewidth=0.8, capsize=1.6, label=lab, zorder=3,
                   markeredgecolor="white", markeredgewidth=0.4)
    ceil = [noise.loc[s, "table_ceiling"] for s in order]
    a.scatter(x, ceil, marker="_", s=110, color=INK, lw=1.2, zorder=4, label="Repeat-run noise ceiling")
    a.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.axvspan(2.5, 6.6, color="#f4f4f4", zorder=0, lw=0)
    a.set_ylim(-0.42, 1.05)
    a.set_yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
    a.set_ylabel("Nested-CV $R^2$")
    a.set_title("(a) Continuous failure-rate recoverability", loc="left", pad=3)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=2, frameon=False,
             handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2, fontsize=7,
             bbox_transform=a.transAxes)
    grid(a, "y")
    # AssistantBench interval extends below the axis; mark it
    lo = get("assistantbench", "structural", "random")[1]
    if lo < -0.42:
        a.annotate(f"CI to ${lo:.2f}$", xy=(6 - 0.22, -0.42), xytext=(6 - 0.22 - 0.05, -0.33), fontsize=6.5,
                   color=BLUE, ha="right", va="center")
    au = sc.loc[order]
    b.errorbar(x, au.raw_auroc, yerr=[au.raw_auroc - au.raw_auroc_lo, au.raw_auroc_hi - au.raw_auroc],
               fmt="o", ms=3.6, color=BLUE, elinewidth=0.8, capsize=1.6, markeredgecolor="white",
               markeredgewidth=0.4, zorder=3)
    b.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    b.axvspan(2.5, 6.6, color="#f4f4f4", zorder=0, lw=0)
    b.set_ylim(0.1, 1.0)
    b.set_yticks([0.25, 0.5, 0.75, 1.0])
    b.set_ylabel("Fixed-ATDI AUROC")
    b.set_title("(b) Direction-preserving hard-task AUROC (95\\% CI)", loc="left", pad=3)
    b.set_xticks(x, labels, fontsize=7, rotation=28, ha="right", rotation_mode="anchor")
    b.text(6.55, 0.97, r"$^\dagger$exploratory slices, 3--4 runs", ha="right", va="top", fontsize=6.8,
           color=MUTED)
    b.set_xlim(-0.5, 6.6)
    grid(b, "y")
    fig.subplots_adjust(hspace=0.62)
    fig.savefig(out / "fig_boundary_camera_ready.pdf")
    plt.close(fig)


def monotonicity(res, out):
    d = pd.read_csv(res / "P0_capability_monotonicity_per_run.csv")
    d = d[d.included.astype(bool)]
    fig, axes = plt.subplots(3, 1, figsize=(W, 2.05), sharex=True)
    bins = np.linspace(-0.6, 0.6, 37)
    for ax, s, c in zip(axes, ["swebench", "agentdojo", "terminalbench"], [BLUE, ORANGE, AQUA]):
        v = d[d.scope.eq(s)].spearman.dropna()
        ax.hist(v, bins=bins, color=c, edgecolor="white", lw=0.5, zorder=2)
        ax.axvline(0, color=INK, lw=0.7)
        ax.axvline(v.mean(), color=c, lw=0.9, ls=(0, (3, 2)))
        ax.set_title(f"{NAMES[s]}: {len(v)} runs, mean $\\rho = {v.mean():+.3f}$, "
                     f"{(v > 0).mean() * 100:.1f}\\% of runs $>0$", loc="left", fontsize=7.4, pad=1.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel(r"Per-run Spearman $\rho$ between ATDI and task failure")
    axes[-1].set_xlim(-0.6, 0.6)
    fig.subplots_adjust(hspace=0.62)
    fig.savefig(out / "fig_monotonicity_camera_ready.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results/dtdi_reviewer_20261201")
    ap.add_argument("--out", type=Path, default=ROOT / "results/dtdi_reviewer_20261201/figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    profiles(args.results, args.out)
    boundary(args.results, args.out)
    monotonicity(args.results, args.out)


if __name__ == "__main__":
    main()
