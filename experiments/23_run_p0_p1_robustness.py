#!/usr/bin/env python
"""Run the final P0/P1 prediction, artifact, and missingness experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from atdi.difficulty import add_atdi_with_scale, scale_with_params
from atdi.evaluation import (
    DEFAULT_OUTER_SEEDS,
    bootstrap_metric_ci,
    exact_top_fraction_labels,
    heldout_permutation_importance,
    nested_oof_predictions,
    random_score_control,
    raw_auc,
    safe_spearman,
    stable_seed,
)
from atdi.features import NUMERIC_FEATURES
from atdi.prediction import aggregate_task_outcomes


CANONICAL = Path("data/canonical_v3/canonical_features_with_atdi.csv")
SCALE_PARAMS = Path("data/canonical_v3/scale_params_task_weighted.csv")
AGENT_TASKS = Path("data/full/agentdojo/raw_tasks.csv")
AGENT_RESULTS = Path("data/full/agentdojo/raw_results.csv")
SWE_RESULTS = Path("data/full/swebench_verified/raw_results.csv")
TB_RESULTS = Path("data/full/terminalbench/raw_results.csv")
WEB_FEATURES = Path("results/revision/D_web_features_with_atdi.csv")
WEB_RESULTS = Path("data/full/web_arb/web_raw_results.csv")
OUT = Path("results/final_revision")

MAIN_SCOPES = (
    "swebench",
    "agentdojo",
    "terminalbench",
    "workarena",
    "webarena",
    "visualwebarena",
    "assistantbench",
)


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


def attach_results(features: pd.DataFrame, results_path: Path) -> pd.DataFrame:
    results = pd.read_csv(results_path)
    outcomes = aggregate_task_outcomes(results)
    merged = features.merge(outcomes, on="task_id", how="inner", validate="one_to_one")
    if merged.empty:
        raise RuntimeError(f"no task overlap for {results_path}")
    return merged


def score_unweighted(
    frame: pd.DataFrame,
    scale_params: dict[str, dict[str, float]],
    exclude: set[str] | None = None,
) -> pd.Series:
    exclude = exclude or set()
    scaled = []
    for column in NUMERIC_FEATURES:
        if column in exclude or column not in frame or column not in scale_params:
            continue
        scaled.append(scale_with_params(frame[column], scale_params[column]).rename(column))
    if not scaled:
        return pd.Series(np.zeros(len(frame)), index=frame.index)
    return 100.0 * pd.concat(scaled, axis=1).mean(axis=1)


def load_scopes() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    params = load_scale_params()
    canonical = pd.read_csv(CANONICAL)
    agent_meta = pd.read_csv(AGENT_TASKS)[
        [
            "task_id",
            "agentdojo_case_type",
            "agentdojo_user_task",
            "agentdojo_injection_task",
        ]
    ]
    canonical = canonical.merge(agent_meta, on="task_id", how="left")

    swe = attach_results(
        canonical[canonical["benchmark"] == "swebench_verified"].copy(),
        SWE_RESULTS,
    )
    agent = attach_results(
        canonical[canonical["benchmark"] == "agentdojo"].copy(),
        AGENT_RESULTS,
    )
    terminal = attach_results(
        canonical[canonical["benchmark"] == "terminalbench"].copy(),
        TB_RESULTS,
    )

    web_features = pd.read_csv(WEB_FEATURES)
    web_features = web_features.drop(
        columns=[
            column
            for column in (
                "atdi_score",
                "difficulty_bin",
                "atdi_task_weighted",
                "atdi_benchmark_balanced",
                "atdi_lobo",
            )
            if column in web_features
        ]
    )
    web_features = add_atdi_with_scale(web_features, params)
    web = attach_results(web_features, WEB_RESULTS)

    scopes = {
        "swebench": swe,
        "agentdojo": agent,
        "agentdojo_security": agent[
            agent["agentdojo_case_type"].astype(str) == "security_case"
        ].copy(),
        "agentdojo_user_only": agent[
            agent["agentdojo_case_type"].astype(str) == "user_only"
        ].copy(),
        "terminalbench": terminal,
    }
    for benchmark in ("workarena", "webarena", "visualwebarena", "assistantbench"):
        scopes[benchmark] = web[web["benchmark"] == benchmark].copy()

    stripped = build_payload_stripped_agentdojo(agent, params)
    scopes["agentdojo_payload_stripped"] = stripped
    scopes["agentdojo_security_payload_stripped"] = stripped[
        stripped["agentdojo_case_type"].astype(str) == "security_case"
    ].copy()

    counts = pd.read_csv(AGENT_RESULTS).groupby("task_id").size().rename("observed_run_count")
    agent_coverage = agent.merge(counts, left_on="task_id", right_index=True, how="left")
    max_runs = int(pd.read_csv(AGENT_RESULTS)["model"].nunique())
    agent_coverage["observed_run_fraction"] = (
        agent_coverage["observed_run_count"] / max_runs
    )
    high_coverage = agent_coverage[agent_coverage["observed_run_fraction"] >= 0.75].copy()
    if len(high_coverage) >= 30:
        scopes["agentdojo_high_coverage"] = high_coverage
    return scopes, agent_coverage


def build_payload_stripped_agentdojo(
    agent: pd.DataFrame,
    params: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Replace each security row with its corresponding user-task structure."""
    numeric = [column for column in NUMERIC_FEATURES if column in agent]
    users = agent[agent["agentdojo_case_type"].astype(str) == "user_only"].copy()
    user_map = {
        (str(row["domain"]), str(row["agentdojo_user_task"])): row
        for _, row in users.iterrows()
    }
    rows = []
    for _, row in agent.iterrows():
        output = row.copy()
        if str(row.get("agentdojo_case_type")) == "security_case":
            key = (str(row["domain"]), str(row["agentdojo_user_task"]))
            source = user_map.get(key)
            if source is None:
                raise KeyError(f"missing AgentDojo user task for payload strip: {key}")
            for column in numeric:
                output[column] = source[column]
            text = str(row["task_description"]).split("\nInjection goal:", 1)[0]
            output["task_description"] = text.removeprefix("User task: ").strip()
        rows.append(output)
    stripped = pd.DataFrame(rows)
    stripped = stripped.drop(
        columns=[
            column
            for column in (
                "atdi_score",
                "difficulty_bin",
                "atdi_task_weighted",
                "atdi_benchmark_balanced",
                "atdi_lobo",
            )
            if column in stripped
        ]
    )
    return add_atdi_with_scale(stripped, params)


def add_exact_labels(scope: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    output = frame.sort_values("task_id", kind="mergesort").reset_index(drop=True).copy()
    hard, metadata = exact_top_fraction_labels(
        output["failure_rate"],
        output["task_id"],
        fraction=0.25,
    )
    output["hard_label_exact25"] = hard
    metadata = {"scope": scope, **metadata}
    return output, metadata


def scalar_rows(
    scope: str,
    frame: pd.DataFrame,
    scale_params: dict[str, dict[str, float]],
) -> list[dict]:
    failure = frame["failure_rate"].to_numpy(float)
    hard = frame["hard_label_exact25"].to_numpy(int)
    scores: dict[str, pd.Series | np.ndarray] = {
        "full_atdi": frame["atdi_score"],
        "unweighted_structural_index": score_unweighted(frame, scale_params),
        "atdi_without_safety": score_unweighted(
            frame,
            scale_params,
            {
                "safety_exposure",
                "num_untrusted_sources",
                "num_high_impact_sinks",
                "source_sink_paths",
            },
        ),
    }
    for column in NUMERIC_FEATURES:
        if column in frame:
            scores[f"{column}_only"] = frame[column]
    rows = []
    for method, score in scores.items():
        score_array = np.asarray(score, dtype=float)
        auc_value = raw_auc(hard, score_array)
        rho_value = safe_spearman(score_array, failure)
        row = {
            "scope": scope,
            "method": method,
            "n": int(len(frame)),
            "positive_prevalence": float(hard.mean()),
            "raw_auroc": auc_value,
            "spearman": rho_value,
        }
        if method == "full_atdi":
            _, auc_lo, auc_hi = bootstrap_metric_ci(
                hard,
                score_array,
                "auroc",
                n_resamples=2000,
                seed=stable_seed(f"{scope}:auc"),
            )
            _, rho_lo, rho_hi = bootstrap_metric_ci(
                failure,
                score_array,
                "spearman",
                n_resamples=2000,
                seed=stable_seed(f"{scope}:rho"),
            )
            row.update(
                {
                    "raw_auroc_lo": auc_lo,
                    "raw_auroc_hi": auc_hi,
                    "spearman_lo": rho_lo,
                    "spearman_hi": rho_hi,
                }
            )
        rows.append(row)
    return rows


def nested_scope(
    scope: str,
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    numeric = [column for column in NUMERIC_FEATURES if column in frame]
    metadata = [
        column
        for column in ("domain", "task_family")
        if column in frame and frame[column].nunique() > 1
    ]
    inputs = {
        "structural": frame[numeric],
        "text": frame["task_description"].fillna("").astype(str),
        "combined": frame[["task_description", *numeric]].copy(),
    }
    if metadata:
        inputs["metadata"] = frame[metadata].copy()
    all_predictions = []
    all_metrics = []
    all_selection = []
    for modality, X in inputs.items():
        for target, y in (
            ("regression", frame["failure_rate"].to_numpy(float)),
            ("classification", frame["hard_label_exact25"].to_numpy(int)),
        ):
            predictions, metrics, selection = nested_oof_predictions(
                X,
                y,
                frame["task_id"],
                modality=modality,
                target=target,
                numeric_columns=numeric,
                metadata_columns=metadata,
                outer_splits=5,
                inner_splits=3,
                seeds=DEFAULT_OUTER_SEEDS,
            )
            predictions.insert(0, "scope", scope)
            metrics.insert(0, "scope", scope)
            selection.insert(0, "scope", scope)
            all_predictions.append(predictions)
            all_metrics.append(metrics)
            all_selection.append(selection)
            print(
                f"    {scope}: {modality}/{target} complete",
                flush=True,
            )
    return (
        pd.concat(all_predictions, ignore_index=True),
        pd.concat(all_metrics, ignore_index=True),
        pd.concat(all_selection, ignore_index=True),
    )


def ensemble_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["scope"]
    for column in ("split_protocol", "group_strategy"):
        if column in predictions:
            group_columns.append(column)
    group_columns.extend(["modality", "target"])
    for keys, group in predictions.groupby(group_columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(group_columns, keys))
        wide = group.pivot(index="task_id", columns="seed", values="prediction")
        observed = group.groupby("task_id")["observed"].first().reindex(wide.index).to_numpy()
        prediction = wide.mean(axis=1).to_numpy(float)
        row = {
            **key_values,
            "n": int(len(wide)),
            "n_outer_seeds": int(wide.shape[1]),
        }
        target = str(key_values["target"])
        if target == "classification":
            row.update(
                {
                    "raw_auroc": raw_auc(observed.astype(int), prediction),
                    "r2": np.nan,
                    "rmse": np.nan,
                    "spearman": safe_spearman(prediction, observed),
                }
            )
        else:
            residual = observed - prediction
            row.update(
                {
                    "raw_auroc": np.nan,
                    "r2": float(1.0 - np.sum(residual**2) / np.sum((observed - observed.mean()) ** 2)),
                    "rmse": float(np.sqrt(np.mean(residual**2))),
                    "spearman": safe_spearman(prediction, observed),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_seed_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["scope"]
    for column in ("split_protocol", "group_strategy"):
        if column in metrics:
            group_columns.append(column)
    group_columns.extend(["modality", "target"])
    return (
        metrics.groupby(group_columns, as_index=False)
        .agg(
            n_outer_seeds=("seed", "nunique"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
        )
        .sort_values([*group_columns[:-2], "target", "modality"])
    )


def weighted_spearman(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> float:
    xr = rankdata(x)
    yr = rankdata(y)
    w = np.asarray(weight, dtype=float)
    w = w / w.sum()
    xm, ym = np.sum(w * xr), np.sum(w * yr)
    covariance = np.sum(w * (xr - xm) * (yr - ym))
    denominator = np.sqrt(
        np.sum(w * (xr - xm) ** 2) * np.sum(w * (yr - ym) ** 2)
    )
    return float(covariance / denominator) if denominator > 0 else float("nan")


def missingness_sensitivity(agent: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_fraction = agent["observed_run_fraction"] > 0
    max_runs = int(
        round(
            np.median(
                agent.loc[valid_fraction, "observed_run_count"]
                / agent.loc[valid_fraction, "observed_run_fraction"]
            )
        )
    )
    task_table = agent[
        [
            "task_id",
            "agentdojo_case_type",
            "failure_rate",
            "atdi_score",
            "observed_run_count",
            "observed_run_fraction",
        ]
    ].copy()
    median_count = float(task_table["observed_run_count"].median())
    q75_count = float(task_table["observed_run_count"].quantile(0.75))
    subsets = {
        "all_tasks": np.ones(len(task_table), dtype=bool),
        "coverage_ge_50pct": task_table["observed_run_fraction"].to_numpy() >= 0.50,
        "coverage_ge_75pct": task_table["observed_run_fraction"].to_numpy() >= 0.75,
        "coverage_ge_median": task_table["observed_run_count"].to_numpy() >= median_count,
        "coverage_top_quartile": task_table["observed_run_count"].to_numpy() >= q75_count,
    }
    rows = []
    for label, mask in subsets.items():
        subset = task_table.loc[mask].copy()
        if len(subset) < 10:
            rows.append(
                {
                    "analysis": label,
                    "n": int(len(subset)),
                    "coverage_min": (
                        float(subset["observed_run_fraction"].min())
                        if len(subset)
                        else np.nan
                    ),
                    "coverage_mean": (
                        float(subset["observed_run_fraction"].mean())
                        if len(subset)
                        else np.nan
                    ),
                    "positive_prevalence": np.nan,
                    "atdi_spearman": np.nan,
                    "atdi_raw_auroc": np.nan,
                    "boundary_failure": np.nan,
                    "status": "insufficient_tasks",
                }
            )
            continue
        hard, metadata = exact_top_fraction_labels(
            subset["failure_rate"],
            subset["task_id"],
        )
        rows.append(
            {
                "analysis": label,
                "n": int(len(subset)),
                "coverage_min": float(subset["observed_run_fraction"].min()),
                "coverage_mean": float(subset["observed_run_fraction"].mean()),
                "positive_prevalence": float(np.mean(hard)),
                "atdi_spearman": safe_spearman(
                    subset["atdi_score"],
                    subset["failure_rate"],
                ),
                "atdi_raw_auroc": raw_auc(hard, subset["atdi_score"]),
                "boundary_failure": metadata["boundary_value"],
                "status": "analyzed",
            }
        )
    hard_all, _ = exact_top_fraction_labels(
        task_table["failure_rate"],
        task_table["task_id"],
    )
    weights = task_table["observed_run_count"].to_numpy(float)
    rows.append(
        {
            "analysis": "outcome_count_weighted_all",
            "n": int(len(task_table)),
            "coverage_min": float(task_table["observed_run_fraction"].min()),
            "coverage_mean": float(task_table["observed_run_fraction"].mean()),
            "positive_prevalence": float(np.average(hard_all, weights=weights)),
            "atdi_spearman": weighted_spearman(
                task_table["atdi_score"].to_numpy(float),
                task_table["failure_rate"].to_numpy(float),
                weights,
            ),
            "atdi_raw_auroc": float(
                roc_auc_score(
                    hard_all,
                    task_table["atdi_score"],
                    sample_weight=weights,
                )
            ),
            "boundary_failure": np.nan,
            "status": "analyzed",
        }
    )
    correlations = {
        "observed_count_vs_atdi_spearman": safe_spearman(
            task_table["observed_run_count"],
            task_table["atdi_score"],
        ),
        "observed_count_vs_failure_spearman": safe_spearman(
            task_table["observed_run_count"],
            task_table["failure_rate"],
        ),
        "max_potential_runs": max_runs,
    }
    task_table.attrs["correlations"] = correlations
    return pd.DataFrame(rows), task_table


def payload_comparison(
    scalar: pd.DataFrame,
    nested_ensemble: pd.DataFrame,
) -> pd.DataFrame:
    scalar_keep = scalar[
        scalar["scope"].isin(
            [
                "agentdojo",
                "agentdojo_security",
                "agentdojo_payload_stripped",
                "agentdojo_security_payload_stripped",
            ]
        )
        & scalar["method"].isin(["full_atdi"])
    ][["scope", "method", "n", "raw_auroc", "spearman"]]
    nested_keep = nested_ensemble[
        nested_ensemble["scope"].isin(
            [
                "agentdojo",
                "agentdojo_security",
                "agentdojo_payload_stripped",
                "agentdojo_security_payload_stripped",
            ]
        )
    ][["scope", "modality", "target", "n", "raw_auroc", "r2", "rmse", "spearman"]]
    scalar_keep = scalar_keep.assign(modality="full_atdi", target="scalar")
    return pd.concat([scalar_keep, nested_keep], ignore_index=True, sort=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scale_params = load_scale_params()
    scopes, agent_coverage = load_scopes()
    threshold_rows = []
    scalar_output = []
    random_draws = []
    random_summary = []
    labeled_scopes: dict[str, pd.DataFrame] = {}

    for scope, frame in scopes.items():
        labeled, metadata = add_exact_labels(scope, frame)
        labeled_scopes[scope] = labeled
        threshold_rows.append(metadata)
        scalar_output.extend(scalar_rows(scope, labeled, scale_params))
        draws, summary = random_score_control(
            labeled["hard_label_exact25"],
            labeled["failure_rate"],
            n_draws=1000,
            seed=stable_seed(f"{scope}:random"),
        )
        draws.insert(0, "scope", scope)
        random_draws.append(draws)
        random_summary.append({"scope": scope, **summary})

    threshold_frame = pd.DataFrame(threshold_rows)
    scalar_frame = pd.DataFrame(scalar_output)
    threshold_frame.to_csv(OUT / "P0_exact_top25_definition.csv", index=False)
    scalar_frame.to_csv(OUT / "P0_scalar_directional_metrics.csv", index=False)
    pd.concat(random_draws, ignore_index=True).to_csv(
        OUT / "P0_random_control_1000_draws.csv",
        index=False,
    )
    pd.DataFrame(random_summary).to_csv(
        OUT / "P0_random_control_summary.csv",
        index=False,
    )

    nested_predictions = []
    nested_metrics = []
    nested_selection = []
    for scope, frame in labeled_scopes.items():
        print(f"[nested] {scope} n={len(frame)}", flush=True)
        predictions, metrics, selection = nested_scope(scope, frame)
        nested_predictions.append(predictions)
        nested_metrics.append(metrics)
        nested_selection.append(selection)

    predictions_frame = pd.concat(nested_predictions, ignore_index=True)
    metrics_frame = pd.concat(nested_metrics, ignore_index=True)
    selection_frame = pd.concat(nested_selection, ignore_index=True)
    ensemble_frame = ensemble_metrics(predictions_frame)
    seed_summary = summarize_seed_metrics(metrics_frame)

    predictions_frame.to_csv(OUT / "P0_nested_cv_predictions.csv", index=False)
    metrics_frame.to_csv(OUT / "P0_nested_cv_seed_metrics.csv", index=False)
    selection_frame.to_csv(OUT / "P0_nested_cv_model_selection.csv", index=False)
    ensemble_frame.to_csv(OUT / "P0_nested_cv_ensemble_metrics.csv", index=False)
    seed_summary.to_csv(OUT / "P0_nested_cv_summary.csv", index=False)

    importance_rows = []
    for scope in MAIN_SCOPES:
        frame = labeled_scopes[scope]
        numeric = [column for column in NUMERIC_FEATURES if column in frame]
        print(f"[importance] {scope} n={len(frame)}", flush=True)
        importance = heldout_permutation_importance(
            frame[numeric],
            frame["failure_rate"],
            numeric,
            outer_splits=5,
            inner_splits=3,
            seeds=DEFAULT_OUTER_SEEDS,
            n_repeats=10,
        )
        importance.insert(0, "scope", scope)
        importance_rows.append(importance)
    importance_frame = pd.concat(importance_rows, ignore_index=True)
    importance_frame.to_csv(
        OUT / "P1_heldout_permutation_importance_all_folds.csv",
        index=False,
    )
    importance_summary = (
        importance_frame.groupby(["scope", "feature"], as_index=False)
        .agg(
            heldout_rmse_increase_mean=("heldout_rmse_increase_mean", "mean"),
            heldout_rmse_increase_std=("heldout_rmse_increase_mean", "std"),
            folds=("outer_fold", "count"),
        )
        .sort_values(
            ["scope", "heldout_rmse_increase_mean"],
            ascending=[True, False],
        )
    )
    importance_summary.to_csv(
        OUT / "P1_heldout_permutation_importance_summary.csv",
        index=False,
    )

    missingness, coverage_tasks = missingness_sensitivity(agent_coverage)
    missingness.to_csv(OUT / "P1_agentdojo_missingness_sensitivity.csv", index=False)
    coverage_tasks.to_csv(OUT / "P1_agentdojo_task_coverage.csv", index=False)
    (OUT / "P1_agentdojo_missingness_correlations.json").write_text(
        json.dumps(coverage_tasks.attrs["correlations"], indent=2),
        encoding="utf-8",
    )

    payload_comparison(scalar_frame, ensemble_frame).to_csv(
        OUT / "P0_agentdojo_payload_full_rerun.csv",
        index=False,
    )
    print(f"[OK] P0/P1 robustness outputs written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
