#!/usr/bin/env python
"""Generate publication figures from final_revision result tables."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


RESULTS = Path("results/final_revision")
OUT = Path(os.environ.get("ATDI_FIGURE_OUT", "figures/final_revision"))
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#8FB9DE"
LIGHT_BLUE = "#D8E8F5"
GREEN = "#9FCFB7"
ORANGE = "#F3BF8A"
RED = "#E9A3A8"
GRAY = "#AAB3BC"
LIGHT_GRAY = "#DFE7EF"
INK = "#33414F"
EDGE = "#687887"
GRID = "#C9D3DC"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": EDGE,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": GRID,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_all(fig: plt.Figure, stem: str) -> None:
    for extension in ("pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{extension}", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def figure_framework(proxy_label: str = "human ratings | patch-complexity proxy") -> None:
    fig = plt.figure(figsize=(13.2, 5.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Static-Structure Recoverability Framework",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.895,
        "Outcome-independent composition audit, followed by outcome-conditioned robustness tests where public run-by-task matrices exist",
        ha="center",
        va="center",
        fontsize=9.5,
    )

    columns = [
        (0.035, 0.295, "#EFF6FC", "#6E91B5", "I. Versioned Canonical Scope"),
        (0.355, 0.295, "#F0F8F3", "#719B82", "II. Fixed Static Representation"),
        (0.675, 0.29, "#FFF7EF", "#B88A68", "III. Evaluation and Robustness"),
    ]
    for x, width, face, edge, title in columns:
        panel = FancyBboxPatch(
            (x, 0.08),
            width,
            0.76,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
        )
        ax.add_patch(panel)
        ax.text(
            x + width / 2,
            0.795,
            title,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=edge,
        )

    def inner_box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        lines: list[str],
        edge: str,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.008",
            facecolor="white",
            edgecolor=edge,
            linewidth=0.8,
        )
        ax.add_patch(patch)
        ax.text(
            x + 0.012,
            y + height - 0.035,
            title,
            ha="left",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=edge,
        )
        ax.text(
            x + 0.014,
            y + height - 0.083,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=8,
            linespacing=1.35,
        )

    inner_box(
        0.052,
        0.50,
        0.26,
        0.245,
        "Seven benchmark snapshots",
        [
            "SWE-bench Verified     AgentDojo",
            "WorkArena                  Terminal-Bench 2.0",
            "AssistantBench           WebArena-Verified",
            "MiniWoB++",
        ],
        "#6E91B5",
    )
    inner_box(
        0.052,
        0.16,
        0.26,
        0.285,
        "Canonicalization audit",
        [
            "22,509 raw rows",
            r"$\downarrow$ versioned rules + manifests",
            "13,879 canonical tasks",
            "",
            "WorkArena: 19,915 raw",
            r"$\rightarrow$ 11,285 canonical",
        ],
        "#6E91B5",
    )

    inner_box(
        0.372,
        0.49,
        0.26,
        0.255,
        "Audited feature family",
        [
            "23 deterministic numeric task-side fields",
            "19 directly weighted by fixed ATDI",
            "instruction | tools | dependency",
            "memory/search | observability | safety",
            "No outcomes and no LLM calls",
        ],
        "#719B82",
    )
    inner_box(
        0.372,
        0.16,
        0.26,
        0.275,
        "Fixed ATDI probe",
        [
            r"$\widetilde{z}_{ij}=\mathrm{clip}((x_{ij}-\ell_j)/(u_j-\ell_j),0,1)$",
            r"$s_i=100[\sum_{j\in J}w_j\widetilde{z}_{ij}+.035(1-\widetilde{c}_i)]/1.315$",
            "",
            r"easy $\leq35$ | medium $(35,55]$",
            r"hard $(55,75]$ | extreme $>75$",
            "Pooled canonical 5th/95th scaling",
        ],
        "#719B82",
    )

    inner_box(
        0.692,
        0.52,
        0.255,
        0.225,
        "Nested outcome validation",
        [
            "Outer 5-fold x 3 seeds; inner 3-fold",
            r"Primary: $R^2$, RMSE, Spearman",
            "Auxiliary: raw AUROC, exact top-25%",
            "1,000 random-score controls",
        ],
        "#B88A68",
    )
    inner_box(
        0.692,
        0.29,
        0.255,
        0.185,
        "Sensitivity analyses",
        [
            "payload re-extraction | missingness",
            "shared scaling | held-out importance",
            proxy_label,
        ],
        "#B88A68",
    )
    inner_box(
        0.692,
        0.11,
        0.255,
        0.135,
        "Subset inference",
        [
            "500 matched seeds for ATDI-stratified",
            "paired tests + Holm correction",
        ],
        "#B88A68",
    )

    for start, end in [((0.325, 0.46), (0.35, 0.46)), ((0.645, 0.46), (0.67, 0.46))]:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=1.4,
                color=EDGE,
            )
        )
    ax.text(
        0.5,
        0.035,
        "Interpretation: empirical recoverability within the audited representation and learner family, not a causal decomposition or theoretical upper bound",
        ha="center",
        va="center",
        fontsize=8.5,
        fontstyle="italic",
    )
    save_all(fig, "fig_framework_final_ultraclear")


def figure_profiles() -> None:
    profile = pd.read_csv(RESULTS / "canonical_profile_primary.csv")
    order = [
        "swebench_verified",
        "agentdojo",
        "workarena",
        "terminalbench",
        "assistantbench",
        "webarena_verified",
        "miniwob",
    ]
    labels = {
        "swebench_verified": "SWE-bench Verified",
        "agentdojo": "AgentDojo",
        "workarena": "WorkArena",
        "terminalbench": "Terminal-Bench 2.0",
        "assistantbench": "AssistantBench",
        "webarena_verified": "WebArena-Verified",
        "miniwob": "MiniWoB++",
    }
    frame = profile.set_index("benchmark").loc[order]
    counts = frame[["easy", "medium", "hard", "extreme"]].div(frame["n"], axis=0)
    fig, ax = plt.subplots(figsize=(9.8, 3.7), constrained_layout=True)
    left = np.zeros(len(frame))
    colors = [LIGHT_BLUE, BLUE, ORANGE, RED]
    for column, color, label in zip(counts.columns, colors, ["Easy", "Medium", "Hard", "Extreme"]):
        ax.barh(
            np.arange(len(frame)),
            counts[column],
            left=left,
            height=0.62,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            label=label,
        )
        left += counts[column].to_numpy(float)
    ax.set_yticks(np.arange(len(frame)), [labels[value] for value in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.115)
    ax.set_xlabel("Share of canonical tasks by structural-difficulty stratum")
    for index, mean_value in enumerate(frame["mean_atdi"]):
        ax.text(
            1.018,
            index,
            rf"$\bar{{s}}$={mean_value:.1f}",
            va="center",
            fontsize=7.8,
            clip_on=False,
        )
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    save_all(fig, "fig_profiles_canonical_ultraclear")


def figure_predictivity(structural_label: str = "Structural predictor (nested CV)") -> None:
    scalar = pd.read_csv(RESULTS / "P0_scalar_directional_metrics.csv")
    nested = pd.read_csv(RESULTS / "P0_nested_cv_ensemble_metrics.csv")
    order = [
        "swebench",
        "agentdojo",
        "terminalbench",
        "workarena",
        "webarena",
        "visualwebarena",
        "assistantbench",
    ]
    labels = {
        "swebench": "SWE-bench\n(code)",
        "agentdojo": "AgentDojo\n(tool safety)",
        "terminalbench": "Terminal-Bench\n(terminal/OS)",
        "workarena": "WorkArena\n(workflow)",
        "webarena": "WebArena\n(web nav.)",
        "visualwebarena": "VisualWebArena\n(visual; validation)",
        "assistantbench": "AssistantBench\n(open web)",
    }
    atdi = (
        scalar[(scalar["method"] == "full_atdi") & scalar["scope"].isin(order)]
        .set_index("scope")
        .loc[order]
    )
    structural = (
        nested[
            (nested["target"] == "classification")
            & nested["scope"].isin(order)
            & (nested["modality"] == "structural")
        ]
        .set_index("scope")
        .loc[order]
    )
    x = np.arange(len(order))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.24, top=0.735)
    ax.bar(
        x - width / 2,
        atdi["raw_auroc"],
        width,
        color=BLUE,
        edgecolor=EDGE,
        linewidth=0.55,
        label="Full ATDI (fixed index, 95% CI)",
    )
    lower = atdi["raw_auroc"] - atdi["raw_auroc_lo"]
    upper = atdi["raw_auroc_hi"] - atdi["raw_auroc"]
    ax.errorbar(
        x - width / 2,
        atdi["raw_auroc"],
        yerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor=EDGE,
        elinewidth=1.1,
        capsize=3,
    )
    ax.bar(
        x + width / 2,
        structural["raw_auroc"],
        width,
        color=LIGHT_GRAY,
        edgecolor=EDGE,
        linewidth=0.55,
        label=structural_label,
    )
    ax.axhline(0.5, color=EDGE, linestyle="--", linewidth=1.1, label="Chance (0.5)")
    ax.set_xticks(x, [labels[value] for value in order])
    ax.set_ylim(0.20, 1.0)
    ax.set_ylabel("Raw direction-preserving hard-task AUROC")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.suptitle(
        "Static task-side discrimination is regime-dependent under exact top-25% labels",
        y=0.98,
        fontsize=11,
    )
    fig.legend(
        handles,
        legend_labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    save_all(fig, "fig_predictivity_raw_nested_ultraclear")


def figure_monotonicity() -> None:
    per_run = pd.read_csv(RESULTS / "P0_capability_monotonicity_per_run.csv")
    summary = pd.read_csv(RESULTS / "P0_capability_monotonicity_summary.csv").set_index("scope")
    config = [
        ("swebench", BLUE, "SWE-bench (code)"),
        ("agentdojo", GREEN, "AgentDojo (tool safety)"),
        ("terminalbench", RED, "Terminal-Bench (terminal/OS)"),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 3.45))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.84)
    bins = np.linspace(-0.65, 0.65, 22)
    for scope, color, label in config:
        values = per_run.loc[
            (per_run["scope"] == scope) & per_run["included"].astype(bool),
            "spearman",
        ].dropna()
        mean_value = float(summary.loc[scope, "mean_spearman"])
        positive = 100.0 * float(summary.loc[scope, "positive_fraction"])
        valid = int(summary.loc[scope, "valid_runs"])
        ax.hist(
            values,
            bins=bins,
            alpha=0.68,
            color=color,
            edgecolor="white",
            linewidth=0.3,
            label=f"{label} (n={valid}, mean={mean_value:+.2f}, {positive:.1f}% >0)",
        )
        ax.axvline(mean_value, color=color, linestyle="--", linewidth=1.2)
    ax.axvline(0, color=EDGE, linewidth=0.9)
    ax.text(
        0.012,
        0.955,
        "no ordering",
        transform=ax.get_xaxis_transform(),
        va="top",
        fontsize=6.6,
    )
    ax.set_xlim(-0.65, 0.65)
    ax.set_xlabel("Per-run Spearman(structural difficulty, failure)")
    ax.set_ylabel("Number of evaluated runs")
    ax.set_title(
        "Capability monotonicity is regime-dependent: positive on code and safety"
    )
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.992, 0.985),
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        framealpha=0.96,
        fontsize=6.0,
        borderpad=0.35,
        labelspacing=0.35,
        handlelength=2.1,
    )
    ax.grid(axis="y", alpha=0.18)
    save_all(fig, "fig_monotonicity_canonical_ultraclear")


def figure_external() -> None:
    human = pd.read_csv(RESULTS / "P1_human_difficulty_proxy.csv")
    gold = pd.read_csv(RESULTS / "P1_gold_patch_proxy_correlations.csv")
    human_colors = ["#5F8FB8", "#88AFCE", "#B5C7D8"]
    proxy_colors = ["#D79A64", "#78A992", "#5F8FB8"]
    human_order = ["overall_difficulty", "visual_difficulty", "reasoning_difficulty"]
    human_labels = ["Overall", "Visual", "Reasoning"]
    human_frame = human.set_index("external_proxy").loc[human_order]
    gold_pairs = [
        ("failure_rate", "gold_hunks", "Failure vs. gold"),
        ("min_required_steps", "gold_hunks", "Min-steps vs. gold"),
        ("atdi_score", "gold_hunks", "ATDI vs. gold"),
    ]
    gold_values = []
    for predictor, proxy, label in gold_pairs:
        value = gold[
            (gold["predictor"] == predictor) & (gold["external_proxy"] == proxy)
        ].iloc[0]
        gold_values.append((label, float(value["spearman"])))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.05))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.20,
        top=0.86,
        wspace=0.30,
    )
    axes[0].barh(
        human_labels,
        human_frame["spearman"],
        color=human_colors,
        edgecolor="white",
        linewidth=0.7,
        height=0.78,
    )
    axes[0].axvline(0, color=EDGE, linewidth=0.8)
    for index, value in enumerate(human_frame["spearman"]):
        axes[0].text(
            value + (0.012 if value >= 0 else -0.012),
            index,
            f"{value:.2f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    axes[0].set_xlim(-0.20, 0.48)
    axes[0].set_xlabel(r"Spearman $\rho$ (ATDI vs. human proxy)")
    axes[0].set_title("(a) Human difficulty ratings")

    names = [value[0] for value in gold_values]
    values = [value[1] for value in gold_values]
    axes[1].barh(
        names,
        values,
        color=proxy_colors,
        edgecolor="white",
        linewidth=0.7,
        height=0.78,
    )
    for index, value in enumerate(values):
        axes[1].text(value + 0.012, index, f"{value:.2f}", va="center", fontsize=8)
    axes[1].set_xlim(0, 0.49)
    axes[1].set_xlabel(r"Spearman $\rho$ (human-produced patch proxy)")
    axes[1].set_title("(b) SWE-bench patch complexity")
    for ax in axes:
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D5DDE4", linewidth=0.6, alpha=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    save_all(fig, "fig_external_proxies_ultraclear")


def figure_subset() -> None:
    summary = pd.read_csv(RESULTS / "P0_subset_matched_summary.csv")
    scopes = [
        ("swebench", "SWE-bench (code)"),
        ("agentdojo", "AgentDojo (tool safety)"),
        ("terminalbench", "Terminal-Bench (terminal/OS)"),
    ]
    methods = [
        ("random", GRAY, "o", "Random"),
        ("atdi_stratified", BLUE, "s", "ATDI-stratified (pre-specified)"),
        ("anchor_points", ORANGE, "^", "Outcome-space anchors"),
        ("irt_difficulty", GREEN, "D", "Rasch pass-rate proxy"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.55), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.18, top=0.70, wspace=0.12)
    for ax, (scope, title) in zip(axes, scopes):
        scope_frame = summary[summary["scope"] == scope]
        for method, color, marker, label in methods:
            selected = scope_frame[scope_frame["method"] == method].sort_values("k")
            ax.plot(
                selected["k"],
                selected["spearman_mean"],
                marker=marker,
                markersize=4,
                linewidth=1.3,
                color=color,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel(r"Subset size $k$")
        ax.grid(alpha=0.22)
        ax.set_xticks(sorted(scope_frame["k"].unique()))
    axes[0].set_ylabel("Leaderboard rank fidelity (Spearman)")
    axes[0].set_ylim(0.65, 1.01)
    fig.suptitle(
        "Matched-seed subset evaluation: structural stratification does not dominate random",
        y=0.98,
        fontsize=11,
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=4,
        frameon=False,
        fontsize=7,
    )
    save_all(fig, "fig_subset_matched_holm_ultraclear")


def figure_scaling() -> None:
    data = pd.read_csv(RESULTS / "canonical_profiles_scaling_sensitivity.csv")
    order = [
        "swebench_verified",
        "agentdojo",
        "workarena",
        "terminalbench",
        "assistantbench",
        "webarena_verified",
        "miniwob",
    ]
    labels = ["SWE", "ADojo", "Work", "TB", "Assist", "Web", "Mini"]
    schemes = [
        ("task_weighted_pooled", BLUE, "Task-weighted pooled"),
        ("benchmark_balanced", GREEN, "Benchmark-balanced"),
        ("leave_one_benchmark_out", ORANGE, "Leave-one-benchmark-out"),
    ]
    x = np.arange(len(order))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 3.45))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.18, top=0.70)
    for offset, (scheme, color, label) in enumerate(schemes):
        frame = data[data["scheme"] == scheme].set_index("benchmark").loc[order]
        ax.bar(
            x + (offset - 1) * width,
            frame["mean_atdi"],
            width,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            label=label,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean ATDI")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.suptitle(
        "Benchmark profiles are stable across shared-scaling choices",
        y=0.98,
        fontsize=11,
    )
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.885),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save_all(fig, "fig_scaling_sensitivity_ultraclear")


def figure_payload() -> None:
    data = pd.read_csv(RESULTS / "P0_agentdojo_payload_full_rerun.csv")
    scopes = ["agentdojo", "agentdojo_payload_stripped"]
    labels = ["Full payload", "Payload stripped"]
    methods = ["full_atdi", "structural", "text", "combined"]
    values_auc = []
    values_r2 = []
    for scope in scopes:
        auc_row = data[
            (data["scope"] == scope)
            & (data["target"].isin(["scalar", "classification"]))
        ]
        r2_row = data[(data["scope"] == scope) & (data["target"] == "regression")]
        auc_map = {}
        r2_map = {}
        for method in methods:
            modality = "full_atdi" if method == "full_atdi" else method
            selected_auc = auc_row[auc_row["modality"] == modality]
            auc_map[method] = (
                float(selected_auc.iloc[0]["raw_auroc"]) if len(selected_auc) else np.nan
            )
            selected_r2 = r2_row[r2_row["modality"] == modality]
            r2_map[method] = float(selected_r2.iloc[0]["r2"]) if len(selected_r2) else np.nan
        values_auc.append(auc_map)
        values_r2.append(r2_map)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.18, top=0.73, wspace=0.22)
    colors = [BLUE, LIGHT_GRAY, ORANGE, GREEN]
    width = 0.18
    x = np.arange(len(scopes))
    for index, (method, color) in enumerate(zip(methods, colors)):
        axes[0].bar(
            x + (index - 1.5) * width,
            [value[method] for value in values_auc],
            width,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            label={
                "full_atdi": "Full ATDI",
                "structural": "Structural",
                "text": "Text",
                "combined": "Combined",
            }[method],
        )
        axes[1].bar(
            x + (index - 1.5) * width,
            [value[method] for value in values_r2],
            width,
            color=color,
            edgecolor="white",
            linewidth=0.35,
        )
    axes[0].axhline(0.5, color=EDGE, linestyle="--", linewidth=1)
    axes[0].set_ylabel("Raw AUROC")
    axes[0].set_title("(a) Exact-top-25% discrimination")
    axes[1].axhline(0, color=EDGE, linestyle="--", linewidth=1)
    axes[1].set_ylabel(r"Nested-CV $R^2$")
    axes[1].set_title("(b) Continuous failure-rate prediction")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=4,
        frameon=False,
        fontsize=7,
    )
    save_all(fig, "fig_agentdojo_payload_full_rerun_ultraclear")


def figure_missingness() -> None:
    data = pd.read_csv(RESULTS / "P1_agentdojo_missingness_sensitivity.csv")
    data = (
        data[
            data["analysis"].isin(
                ["all_tasks", "coverage_ge_50pct", "outcome_count_weighted_all"]
            )
        ]
        .copy()
        .set_index("analysis")
        .loc[
            ["all_tasks", "coverage_ge_50pct", "outcome_count_weighted_all"]
        ]
        .reset_index()
    )
    labels = {
        "all_tasks": "All tasks",
        "coverage_ge_50pct": r"Coverage $\geq$50%",
        "outcome_count_weighted_all": "Outcome-count weighted",
    }
    data["label"] = data["analysis"].map(labels)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), constrained_layout=True)
    x = np.arange(len(data))
    width = 0.38
    ax.bar(x - width / 2, data["atdi_raw_auroc"], width, color=BLUE, label="Raw AUROC")
    ax.bar(x + width / 2, data["atdi_spearman"], width, color=GREEN, label="Spearman")
    ax.axhline(0.5, color=EDGE, linestyle="--", linewidth=0.9)
    ax.axhline(0, color=EDGE, linewidth=0.7)
    ax.set_xticks(x, data["label"], rotation=8, ha="right")
    ax.set_title("AgentDojo signal under observed-outcome coverage restrictions")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save_all(fig, "fig_agentdojo_missingness_ultraclear")


def figure_permutation_importance() -> None:
    data = pd.read_csv(
        RESULTS / "P1_heldout_permutation_importance_summary.csv"
    )
    order = [
        ("swebench", "SWE-bench Verified"),
        ("agentdojo", "AgentDojo"),
        ("terminalbench", "Terminal-Bench 2.0"),
        ("workarena", "WorkArena"),
        ("webarena", "WebArena-Verified"),
        ("visualwebarena", "VisualWebArena"),
        ("assistantbench", "AssistantBench"),
    ]
    display = {
        "instruction_length_tokens": "instruction length",
        "num_constraints": "constraints",
        "num_tools": "tools",
        "num_read_tools": "read tools",
        "num_write_tools": "write tools",
        "read_write_ratio": "read/write ratio",
        "min_required_steps": "minimum steps",
        "dependency_depth": "dependency depth",
        "branching_factor": "branching factor",
        "memory_items": "memory items",
        "observability_gap": "observability gap",
        "num_untrusted_sources": "untrusted sources",
        "num_high_impact_sinks": "high-impact sinks",
        "source_sink_paths": "source-sink paths",
        "has_confirmation": "confirmation",
        "safety_exposure": "safety exposure",
        "irreversible_actions": "irreversible actions",
        "requires_arithmetic": "arithmetic",
        "requires_retrieval": "retrieval",
        "requires_long_context": "long context",
        "tool_dependency_load": "tool dependency",
        "state_burden": "state burden",
        "search_burden": "search burden",
    }
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(10.6, 5.0),
        constrained_layout=True,
    )
    flat = axes.ravel()
    for ax, (scope, title) in zip(flat, order):
        selected = (
            data[data["scope"] == scope]
            .sort_values("heldout_rmse_increase_mean", ascending=False)
            .head(5)
            .sort_values("heldout_rmse_increase_mean")
        )
        values = selected["heldout_rmse_increase_mean"].to_numpy(float)
        errors = selected["heldout_rmse_increase_std"].fillna(0).to_numpy(float)
        labels = [display.get(value, value.replace("_", " ")) for value in selected["feature"]]
        colors = [BLUE if value >= 0 else GRAY for value in values]
        ax.barh(
            np.arange(len(selected)),
            values,
            xerr=errors,
            color=colors,
            edgecolor="white",
            linewidth=0.35,
            error_kw={"elinewidth": 0.7, "capsize": 2},
        )
        ax.axvline(0, color=EDGE, linewidth=0.7)
        ax.set_yticks(np.arange(len(selected)), labels)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    flat[-1].axis("off")
    fig.supxlabel("Increase in outer-fold RMSE after permutation", fontsize=9)
    fig.suptitle(
        "Held-out permutation importance is benchmark-specific",
        fontsize=11,
    )
    save_all(fig, "fig_permutation_importance_ultraclear")


def main() -> None:
    figure_framework()
    figure_profiles()
    figure_predictivity()
    figure_monotonicity()
    figure_external()
    figure_subset()
    figure_scaling()
    figure_payload()
    figure_missingness()
    figure_permutation_importance()
    print(f"[OK] final figures written to {OUT}")


if __name__ == "__main__":
    main()
