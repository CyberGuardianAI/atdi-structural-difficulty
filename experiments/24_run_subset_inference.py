#!/usr/bin/env python
"""Matched-seed subset inference with paired tests and Holm correction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from atdi.evaluation import stable_seed
from atdi.features import NUMERIC_FEATURES
from atdi.prediction import aggregate_task_outcomes
from atdi.subset import (
    ranking_fidelity,
    select_difficulty_stratified,
    select_kcenter,
    select_passrate_median,
    select_random,
)


SEED = 20260519
N_REPEATS = 500
N_PERMUTATIONS = 50000
OUT = Path("results/final_revision")
FEATURES = Path("data/canonical_v3/canonical_features_with_atdi.csv")

SCOPE_CONFIG = {
    "swebench": {
        "benchmark": "swebench_verified",
        "results": Path("data/full/swebench_verified/raw_results.csv"),
        "budgets": [16, 32, 64, 128, 256],
    },
    "agentdojo": {
        "benchmark": "agentdojo",
        "results": Path("data/full/agentdojo/raw_results.csv"),
        "budgets": [16, 32, 64, 128, 256],
    },
    "terminalbench": {
        "benchmark": "terminalbench",
        "results": Path("data/full/terminalbench/raw_results.csv"),
        "budgets": [16, 32, 64],
    },
}


def fast_leaderboard(pivot: pd.DataFrame, ids: list[str] | None = None) -> pd.DataFrame:
    subset = pivot if ids is None else pivot.loc[pivot.index.intersection(ids)]
    scores = subset.mean(axis=0, skipna=True)
    counts = subset.count(axis=0)
    keep = counts[counts > 0].index
    leaderboard = pd.DataFrame(
        {
            "model": keep,
            "mean_success": scores.loc[keep].to_numpy(float),
            "n_runs": counts.loc[keep].to_numpy(int),
        }
    )
    leaderboard = leaderboard.sort_values(
        ["mean_success", "model"],
        ascending=[False, True],
    ).reset_index(drop=True)
    leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
    return leaderboard


def atdi_deterministic(frame: pd.DataFrame, k: int, mode: str) -> list[str]:
    work = frame.copy()
    if mode == "atdi_top_hard":
        return (
            work.sort_values(["atdi_score", "task_id"], ascending=[False, True])
            .head(k)["task_id"]
            .tolist()
        )
    if mode == "atdi_top_easy":
        return (
            work.sort_values(["atdi_score", "task_id"], ascending=[True, True])
            .head(k)["task_id"]
            .tolist()
        )
    if mode == "atdi_median":
        median = float(work["atdi_score"].median())
        work["_distance"] = (work["atdi_score"] - median).abs()
        return work.sort_values(["_distance", "task_id"]).head(k)["task_id"].tolist()
    raise ValueError(mode)


def irt_difficulty(frame: pd.DataFrame, k: int) -> list[str]:
    """Rasch difficulty proxy obtained from marginal item pass rates."""
    probability = frame["mean_success"].clip(1e-3, 1 - 1e-3)
    work = frame.assign(irt_difficulty=-np.log(probability / (1 - probability)))
    work = work.sort_values(["irt_difficulty", "task_id"]).reset_index(drop=True)
    indices = np.linspace(0, len(work) - 1, min(k, len(work))).round().astype(int)
    return work.iloc[indices]["task_id"].tolist()


def anchor_points(pivot: pd.DataFrame, k: int) -> list[str]:
    if len(pivot) <= k:
        return pivot.index.tolist()
    matrix = StandardScaler().fit_transform(pivot.fillna(pivot.mean()).to_numpy(float))
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(matrix)
    selected = []
    for cluster in range(k):
        members = np.where(model.labels_ == cluster)[0]
        if len(members) == 0:
            continue
        distances = np.linalg.norm(matrix[members] - model.cluster_centers_[cluster], axis=1)
        selected.append(pivot.index[members[int(np.argmin(distances))]])
    return selected


def evaluate(pivot: pd.DataFrame, full_lb: pd.DataFrame, ids: list[str]) -> dict[str, float]:
    return ranking_fidelity(full_lb, fast_leaderboard(pivot, ids), top_k=3)


def paired_permutation_pvalue(
    differences: np.ndarray,
    seed: int,
    n_permutations: int = N_PERMUTATIONS,
) -> float:
    differences = differences[np.isfinite(differences)]
    if len(differences) == 0:
        return float("nan")
    observed = float(np.mean(differences))
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    batch_size = 1000
    while completed < n_permutations:
        batch = min(batch_size, n_permutations - completed)
        signs = rng.choice((-1.0, 1.0), size=(batch, len(differences)))
        permuted = np.mean(signs * differences, axis=1)
        exceed += int(np.sum(permuted >= observed))
        completed += batch
    return float((exceed + 1) / (n_permutations + 1))


def paired_ci(differences: np.ndarray, seed: int, n_resamples: int = 5000) -> tuple[float, float]:
    differences = differences[np.isfinite(differences)]
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sample = rng.choice(differences, size=len(differences), replace=True)
        values[index] = np.mean(sample)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(lo), float(hi)


def holm_adjust(p_values: pd.Series) -> pd.Series:
    values = p_values.to_numpy(float)
    order = np.argsort(values, kind="mergesort")
    adjusted = np.full(len(values), np.nan)
    running = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return pd.Series(adjusted, index=p_values.index)


def scope_repeats(
    scope: str,
    features: pd.DataFrame,
    results: pd.DataFrame,
    budgets: list[int],
) -> pd.DataFrame:
    outcomes = aggregate_task_outcomes(results)
    frame = features.merge(outcomes, on="task_id", how="inner", validate="one_to_one")
    pivot = results.pivot_table(
        index="task_id",
        columns="model",
        values="success",
        aggfunc="mean",
    )
    pivot = pivot.loc[pivot.index.intersection(frame["task_id"])]
    frame = frame[frame["task_id"].isin(pivot.index)].copy()
    full_lb = fast_leaderboard(pivot)
    rows = []

    for requested_k in budgets:
        k = min(requested_k, len(frame))
        deterministic = {
            "atdi_top_hard": atdi_deterministic(frame, k, "atdi_top_hard"),
            "atdi_top_easy": atdi_deterministic(frame, k, "atdi_top_easy"),
            "atdi_median": atdi_deterministic(frame, k, "atdi_median"),
            "structure_kcenter": select_kcenter(frame, k),
            "passrate_median": select_passrate_median(frame, k),
            "irt_difficulty": irt_difficulty(frame, k),
            "anchor_points": anchor_points(pivot, k),
        }
        deterministic_metrics = {
            method: evaluate(pivot, full_lb, ids)
            for method, ids in deterministic.items()
        }
        for repeat in range(N_REPEATS):
            matched_seed = stable_seed(f"{scope}:{k}:matched:{repeat}", SEED)
            random_rng = np.random.default_rng(matched_seed)
            atdi_rng = np.random.default_rng(matched_seed)
            methods = {
                "random": select_random(frame, k, random_rng),
                "atdi_stratified": select_difficulty_stratified(frame, k, atdi_rng),
            }
            for method, ids in methods.items():
                rows.append(
                    {
                        "scope": scope,
                        "k": k,
                        "repeat": repeat,
                        "method": method,
                        "pre_specified_primary": method == "atdi_stratified",
                        **evaluate(pivot, full_lb, ids),
                    }
                )
            for method, metrics in deterministic_metrics.items():
                rows.append(
                    {
                        "scope": scope,
                        "k": k,
                        "repeat": repeat,
                        "method": method,
                        "pre_specified_primary": False,
                        **metrics,
                    }
                )
        print(f"    {scope}: k={k} complete", flush=True)
    return pd.DataFrame(rows)


def paired_primary_inference(repeats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scope, k), group in repeats.groupby(["scope", "k"], sort=True):
        random = (
            group[group["method"] == "random"]
            .set_index("repeat")["spearman_rank"]
            .sort_index()
        )
        values = (
            group[group["method"] == "atdi_stratified"]
            .set_index("repeat")["spearman_rank"]
            .sort_index()
        )
        common = random.index.intersection(values.index)
        differences = values.loc[common].to_numpy(float) - random.loc[common].to_numpy(float)
        permutation_p = paired_permutation_pvalue(
            differences,
            stable_seed(f"{scope}:{k}:atdi_stratified:permutation", SEED),
        )
        try:
            wilcoxon_p = float(
                wilcoxon(
                    differences,
                    alternative="greater",
                    zero_method="pratt",
                ).pvalue
            )
        except ValueError:
            wilcoxon_p = 1.0
        ci_lo, ci_hi = paired_ci(
            differences,
            stable_seed(f"{scope}:{k}:atdi_stratified:bootstrap", SEED),
        )
        rows.append(
            {
                "scope": scope,
                "k": int(k),
                "method": "atdi_stratified",
                "pre_specified_primary": True,
                "n_matched_seeds": int(len(common)),
                "method_spearman_mean": float(values.loc[common].mean()),
                "random_spearman_mean": float(random.loc[common].mean()),
                "paired_delta_mean": float(np.mean(differences)),
                "paired_delta_ci_lo": ci_lo,
                "paired_delta_ci_hi": ci_hi,
                "paired_permutation_p": permutation_p,
                "wilcoxon_p": wilcoxon_p,
            }
        )
    frame = pd.DataFrame(rows)
    frame["paired_permutation_p_holm"] = np.nan
    frame["wilcoxon_p_holm"] = np.nan
    for scope, indices in frame.groupby("scope").groups.items():
        frame.loc[indices, "paired_permutation_p_holm"] = holm_adjust(
            frame.loc[indices, "paired_permutation_p"]
        )
        frame.loc[indices, "wilcoxon_p_holm"] = holm_adjust(
            frame.loc[indices, "wilcoxon_p"]
        )
    frame["significant_holm_0_05"] = frame["paired_permutation_p_holm"] < 0.05
    return frame.sort_values(["scope", "k", "method"])


def random_reference_inference(repeats: pd.DataFrame) -> pd.DataFrame:
    """Compare deterministic selectors with the repeated-random reference.

    These are empirical upper-tail probabilities, not paired tests.
    """
    rows = []
    deterministic = {
        "atdi_top_hard",
        "atdi_top_easy",
        "atdi_median",
        "structure_kcenter",
        "passrate_median",
        "irt_difficulty",
        "anchor_points",
    }
    for (scope, k), group in repeats.groupby(["scope", "k"], sort=True):
        random = group[group["method"] == "random"]["spearman_rank"].to_numpy(float)
        for method in sorted(deterministic):
            selected = group[group["method"] == method]["spearman_rank"]
            if selected.empty:
                continue
            value = float(selected.iloc[0])
            p_value = float((1 + np.sum(random >= value)) / (len(random) + 1))
            rows.append(
                {
                    "scope": scope,
                    "k": int(k),
                    "method": method,
                    "method_spearman": value,
                    "random_spearman_mean": float(np.mean(random)),
                    "delta_vs_random_mean": float(value - np.mean(random)),
                    "empirical_upper_tail_p": p_value,
                    "n_random_repeats": int(len(random)),
                    "test_type": "empirical upper-tail probability under repeated random sampling",
                }
            )
    frame = pd.DataFrame(rows)
    frame["empirical_upper_tail_p_holm"] = np.nan
    for scope, indices in frame.groupby("scope").groups.items():
        frame.loc[indices, "empirical_upper_tail_p_holm"] = holm_adjust(
            frame.loc[indices, "empirical_upper_tail_p"]
        )
    frame["significant_holm_0_05"] = frame["empirical_upper_tail_p_holm"] < 0.05
    return frame.sort_values(["scope", "k", "method"])


def summary(repeats: pd.DataFrame) -> pd.DataFrame:
    return (
        repeats.groupby(["scope", "k", "method"], as_index=False)
        .agg(
            spearman_mean=("spearman_rank", "mean"),
            spearman_std=("spearman_rank", "std"),
            kendall_mean=("kendall_rank", "mean"),
            topk_overlap_mean=("topk_overlap", "mean"),
            score_mae_mean=("score_mae", "mean"),
            repeats=("repeat", "nunique"),
        )
        .sort_values(["scope", "k", "spearman_mean"], ascending=[True, True, False])
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(FEATURES)
    all_repeats = []
    for scope, config in SCOPE_CONFIG.items():
        scope_features = features[features["benchmark"] == config["benchmark"]].copy()
        results = pd.read_csv(config["results"])
        print(f"[subset] {scope}", flush=True)
        all_repeats.append(
            scope_repeats(
                scope,
                scope_features,
                results,
                config["budgets"],
            )
        )
    repeats = pd.concat(all_repeats, ignore_index=True)
    repeats.to_csv(OUT / "P0_subset_matched_repeats.csv", index=False)
    summary(repeats).to_csv(OUT / "P0_subset_matched_summary.csv", index=False)
    inference_frame = paired_primary_inference(repeats)
    inference_frame.to_csv(OUT / "P0_subset_paired_inference_holm.csv", index=False)
    inference_frame.to_csv(
        OUT / "P0_subset_primary_atdi_stratified.csv",
        index=False,
    )
    random_reference_inference(repeats).to_csv(
        OUT / "P0_subset_random_reference_inference_holm.csv",
        index=False,
    )
    print(f"[OK] matched subset inference written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
