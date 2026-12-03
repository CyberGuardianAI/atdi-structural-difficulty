#!/usr/bin/env python
"""Recompute monotonicity and external-proxy validation on canonical scores."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from atdi.difficulty import add_atdi_with_scale
from atdi.evaluation import safe_spearman


CANONICAL = Path("data/canonical_v3/canonical_features_with_atdi.csv")
SCALE_PARAMS = Path("data/canonical_v3/scale_params_task_weighted.csv")
WEB_FEATURES = Path("results/revision/D_web_features_with_atdi.csv")
VWA_RATINGS = Path("data/full/agentrewardbench/visualwebarena.csv")
GOLD_PATCH = Path("results/revision/swebench_goldpatch.csv")
OUT = Path("results/final_revision")

MONOTONICITY_CONFIG = {
    "swebench": (
        "swebench_verified",
        Path("data/full/swebench_verified/raw_results.csv"),
    ),
    "agentdojo": (
        "agentdojo",
        Path("data/full/agentdojo/raw_results.csv"),
    ),
    "terminalbench": (
        "terminalbench",
        Path("data/full/terminalbench/raw_results.csv"),
    ),
}


def load_scale_params() -> dict[str, dict[str, float]]:
    frame = pd.read_csv(SCALE_PARAMS)
    return {
        str(row["feature"]): {
            "lo": float(row["lo"]),
            "hi": float(row["hi"]),
            "q_low": float(row["q_low"]),
            "q_high": float(row["q_high"]),
            "mode": str(row["mode"]),
        }
        for _, row in frame.iterrows()
    }


def monotonicity(canonical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for scope, (benchmark, result_path) in MONOTONICITY_CONFIG.items():
        score = canonical[canonical["benchmark"] == benchmark][["task_id", "atdi_score"]]
        result = pd.read_csv(result_path).merge(score, on="task_id", how="inner")
        result["failure"] = 1.0 - pd.to_numeric(result["success"], errors="coerce")
        for model, group in result.groupby("model", sort=True):
            rho = (
                safe_spearman(group["atdi_score"], group["failure"])
                if len(group) >= 10
                else float("nan")
            )
            rows.append(
                {
                    "scope": scope,
                    "model_run": model,
                    "n_observed_tasks": int(len(group)),
                    "spearman": rho,
                    "included": bool(np.isfinite(rho)),
                    "exclusion_reason": "" if len(group) >= 10 else "fewer_than_10_tasks",
                }
            )
    per_run = pd.DataFrame(rows)
    summary = (
        per_run.groupby("scope", as_index=False)
        .agg(
            raw_runs=("model_run", "nunique"),
            valid_runs=("spearman", "count"),
            mean_spearman=("spearman", "mean"),
            median_spearman=("spearman", "median"),
            positive_fraction=(
                "spearman",
                lambda values: float((values.dropna() > 0).mean()),
            ),
            min_observed_tasks=("n_observed_tasks", "min"),
            median_observed_tasks=("n_observed_tasks", "median"),
            max_observed_tasks=("n_observed_tasks", "max"),
        )
        .sort_values("scope")
    )
    return per_run, summary


def human_proxy(params: dict[str, dict[str, float]]) -> pd.DataFrame:
    features = pd.read_csv(WEB_FEATURES)
    features = features[features["benchmark"] == "visualwebarena"].copy()
    features = features.drop(
        columns=[
            column
            for column in ("atdi_score", "difficulty_bin")
            if column in features
        ]
    )
    features = add_atdi_with_scale(features, params)
    features["task_name"] = features["task_id"].str.replace(
        r"^visualwebarena::",
        "",
        regex=True,
    )
    ratings = pd.read_csv(VWA_RATINGS)
    merged = features.merge(ratings, on="task_name", how="inner")
    mapping = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
    rows = []
    for column in ("overall_difficulty", "visual_difficulty", "reasoning_difficulty"):
        numeric = merged[column].astype(str).str.lower().map(mapping)
        valid = numeric.notna()
        rho, p_value = spearmanr(merged.loc[valid, "atdi_score"], numeric[valid])
        rows.append(
            {
                "scope": "visualwebarena",
                "external_proxy": column,
                "n": int(valid.sum()),
                "spearman": float(rho),
                "p_value": float(p_value),
                "interpretation": "ordinal human-rated difficulty proxy",
            }
        )
    return pd.DataFrame(rows)


def gold_patch_proxy(canonical: pd.DataFrame) -> pd.DataFrame:
    swe = canonical[canonical["benchmark"] == "swebench_verified"].copy()
    gold = pd.read_csv(GOLD_PATCH).drop(
        columns=[
            column
            for column in (
                "atdi_score",
                "min_required_steps",
                "search_burden",
                "failure_rate",
            )
            if column in pd.read_csv(GOLD_PATCH, nrows=0).columns
        ]
    )
    results = pd.read_csv("data/full/swebench_verified/raw_results.csv")
    outcomes = (
        results.groupby("task_id", as_index=False)["success"]
        .mean()
        .assign(failure_rate=lambda frame: 1.0 - frame["success"])
        .drop(columns="success")
    )
    merged = swe.merge(gold, on="task_id", how="inner").merge(
        outcomes,
        on="task_id",
        how="inner",
    )
    pairs = [
        ("atdi_score", "gold_lines"),
        ("atdi_score", "gold_files"),
        ("atdi_score", "gold_hunks"),
        ("min_required_steps", "gold_lines"),
        ("min_required_steps", "gold_files"),
        ("min_required_steps", "gold_hunks"),
        ("search_burden", "gold_lines"),
        ("search_burden", "gold_files"),
        ("search_burden", "gold_hunks"),
        ("failure_rate", "gold_lines"),
        ("failure_rate", "gold_files"),
        ("failure_rate", "gold_hunks"),
    ]
    rows = []
    for predictor, proxy in pairs:
        rho, p_value = spearmanr(merged[predictor], merged[proxy])
        rows.append(
            {
                "predictor": predictor,
                "external_proxy": proxy,
                "n": int(len(merged)),
                "spearman": float(rho),
                "p_value": float(p_value),
                "interpretation": "human-produced patch-complexity proxy",
            }
        )
    merged.to_csv(OUT / "P1_swebench_gold_patch_proxy_tasks.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    canonical = pd.read_csv(CANONICAL)
    params = load_scale_params()
    per_run, monotonicity_summary = monotonicity(canonical)
    per_run.to_csv(OUT / "P0_capability_monotonicity_per_run.csv", index=False)
    monotonicity_summary.to_csv(
        OUT / "P0_capability_monotonicity_summary.csv",
        index=False,
    )
    human_proxy(params).to_csv(OUT / "P1_human_difficulty_proxy.csv", index=False)
    gold_patch_proxy(canonical).to_csv(
        OUT / "P1_gold_patch_proxy_correlations.csv",
        index=False,
    )
    print(f"[OK] auxiliary validations written to {OUT}")


if __name__ == "__main__":
    main()
