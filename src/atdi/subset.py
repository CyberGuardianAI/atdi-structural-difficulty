from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from .features import feature_matrix
from .prediction import aggregate_task_outcomes


def leaderboard(results: pd.DataFrame, task_ids: list[str] | None = None) -> pd.DataFrame:
    sub = results if task_ids is None else results[results["task_id"].isin(task_ids)]
    lb = sub.groupby("model").agg(mean_success=("success", "mean"), n_runs=("success", "count")).reset_index()
    lb = lb.sort_values(["mean_success", "model"], ascending=[False, True]).reset_index(drop=True)
    lb["rank"] = np.arange(1, len(lb) + 1)
    return lb


def ranking_fidelity(full_lb: pd.DataFrame, subset_lb: pd.DataFrame, top_k: int = 3) -> dict[str, float]:
    if full_lb.empty or subset_lb.empty:
        return {"spearman_rank": np.nan, "kendall_rank": np.nan, "topk_overlap": np.nan, "score_mae": np.nan, "n_models": 0}
    full_rank = full_lb.set_index("model")["rank"]
    sub_rank = subset_lb.set_index("model")["rank"]
    common = full_rank.index.intersection(sub_rank.index)
    if len(common) < 2:
        return {"spearman_rank": np.nan, "kendall_rank": np.nan, "topk_overlap": np.nan, "score_mae": np.nan, "n_models": len(common)}
    rho, _ = spearmanr(full_rank.loc[common], sub_rank.loc[common])
    tau, _ = kendalltau(full_rank.loc[common], sub_rank.loc[common])
    full_top = set(full_lb.sort_values("rank").head(top_k)["model"])
    sub_top = set(subset_lb.sort_values("rank").head(top_k)["model"])
    full_score = full_lb.set_index("model")["mean_success"].loc[common]
    sub_score = subset_lb.set_index("model")["mean_success"].loc[common]
    return {
        "spearman_rank": float(rho),
        "kendall_rank": float(tau),
        "topk_overlap": float(len(full_top & sub_top) / max(1, min(top_k, len(full_top)))),
        "score_mae": float(np.mean(np.abs(full_score - sub_score))),
        "n_models": int(len(common)),
    }


def select_random(task_metrics: pd.DataFrame, k: int, rng: np.random.Generator) -> list[str]:
    k = min(k, len(task_metrics))
    return rng.choice(task_metrics["task_id"].to_numpy(), size=k, replace=False).tolist()


def select_benchmark_balanced_random(task_metrics: pd.DataFrame, k: int, rng: np.random.Generator) -> list[str]:
    selected = []
    groups = list(task_metrics.groupby("benchmark"))
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    quotas = np.maximum(1, np.floor(k * sizes / sizes.sum()).astype(int))
    while quotas.sum() > k:
        i = int(np.argmax(quotas))
        if quotas[i] > 1:
            quotas[i] -= 1
        else:
            break
    while quotas.sum() < k:
        i = int(np.argmax(sizes - quotas))
        quotas[i] += 1
    for (_, g), q in zip(groups, quotas):
        q = min(int(q), len(g))
        selected.extend(rng.choice(g["task_id"].to_numpy(), size=q, replace=False).tolist())
    if len(selected) < k:
        rem = task_metrics[~task_metrics["task_id"].isin(selected)]
        selected.extend(select_random(rem, k - len(selected), rng))
    return selected[:k]


def select_difficulty_stratified(task_metrics: pd.DataFrame, k: int, rng: np.random.Generator) -> list[str]:
    if "difficulty_bin" not in task_metrics:
        return select_random(task_metrics, k, rng)
    selected = []
    groups = list(task_metrics.groupby("difficulty_bin", observed=True))
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    quotas = np.maximum(1, np.floor(k * sizes / sizes.sum()).astype(int))
    while quotas.sum() > k:
        i = int(np.argmax(quotas))
        if quotas[i] > 1:
            quotas[i] -= 1
        else:
            break
    while quotas.sum() < k:
        i = int(np.argmax(sizes - quotas))
        quotas[i] += 1
    for (_, g), q in zip(groups, quotas):
        q = min(int(q), len(g))
        selected.extend(rng.choice(g["task_id"].to_numpy(), size=q, replace=False).tolist())
    if len(selected) < k:
        rem = task_metrics[~task_metrics["task_id"].isin(selected)]
        selected.extend(select_random(rem, k - len(selected), rng))
    return selected[:k]


def select_passrate_median(task_metrics: pd.DataFrame, k: int) -> list[str]:
    if "mean_success" not in task_metrics:
        raise ValueError("passrate_median requires mean_success in task_metrics")
    df = task_metrics.copy()
    df["distance_to_half"] = (df["mean_success"] - 0.5).abs()
    return df.sort_values(["distance_to_half", "task_id"]).head(k)["task_id"].tolist()


def select_mid_range_30_70(task_metrics: pd.DataFrame, k: int) -> list[str]:
    if "mean_success" not in task_metrics:
        raise ValueError("mid_range_30_70 requires mean_success in task_metrics")
    df = task_metrics.copy()
    df["distance_to_half"] = (df["mean_success"] - 0.5).abs()
    cand = df[(df["mean_success"] >= 0.30) & (df["mean_success"] <= 0.70)].sort_values(["distance_to_half", "task_id"])
    selected = cand.head(k)["task_id"].tolist()
    if len(selected) < k:
        rem = df[~df["task_id"].isin(selected)].sort_values(["distance_to_half", "task_id"])
        selected.extend(rem.head(k - len(selected))["task_id"].tolist())
    return selected[:k]


def select_kcenter(task_metrics: pd.DataFrame, k: int) -> list[str]:
    if len(task_metrics) <= k:
        return task_metrics["task_id"].tolist()
    x, _ = feature_matrix(task_metrics, extra_exclude=[])
    if x.shape[1] == 0:
        return task_metrics.head(k)["task_id"].tolist()
    xs = StandardScaler().fit_transform(x)
    center = xs.mean(axis=0, keepdims=True)
    selected = [int(np.argmin(pairwise_distances(xs, center).ravel()))]
    dist = pairwise_distances(xs, xs[[selected[0]]]).ravel()
    while len(selected) < k:
        nxt = int(np.argmax(dist))
        selected.append(nxt)
        dist = np.minimum(dist, pairwise_distances(xs, xs[[nxt]]).ravel())
    return task_metrics.iloc[selected]["task_id"].tolist()


def select_hybrid_structure_difficulty(task_metrics: pd.DataFrame, k: int) -> list[str]:
    if "difficulty_bin" not in task_metrics:
        return select_kcenter(task_metrics, k)
    selected: list[str] = []
    groups = list(task_metrics.groupby(["benchmark", "difficulty_bin"], observed=True))
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    quotas = np.maximum(1, np.floor(k * sizes / sizes.sum()).astype(int)) if len(groups) else np.array([])
    while quotas.sum() > k:
        i = int(np.argmax(quotas))
        if quotas[i] > 1:
            quotas[i] -= 1
        else:
            break
    while quotas.sum() < k and len(quotas):
        i = int(np.argmax(sizes - quotas))
        quotas[i] += 1
    for (_, g), q in zip(groups, quotas):
        chosen = select_kcenter(g.reset_index(drop=True), min(int(q), len(g)))
        selected.extend(chosen)
    selected = list(dict.fromkeys(selected))
    if len(selected) < k:
        rem = task_metrics[~task_metrics["task_id"].isin(selected)].reset_index(drop=True)
        selected.extend(select_kcenter(rem, k - len(selected)))
    return selected[:k]


def load_official_subset(path: str | None, task_metrics: pd.DataFrame, k: int | None = None) -> list[str] | None:
    if not path:
        return None
    df = pd.read_csv(path)
    if "task_id" not in df.columns:
        raise ValueError("official subset file must contain task_id column")
    ids = [x for x in df["task_id"].astype(str).tolist() if x in set(task_metrics["task_id"].astype(str))]
    if k is not None:
        ids = ids[:k]
    return ids


def evaluate_subset_baselines(
    features: pd.DataFrame,
    results: pd.DataFrame,
    subset_sizes: list[int],
    random_repeats: int = 200,
    random_state: int = 20260519,
    official_subset_path: str | None = None,
    top_k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    task_out = aggregate_task_outcomes(results)
    task_metrics = features.merge(task_out, on="task_id", how="inner")
    if task_metrics.empty:
        raise ValueError("No overlap between features and results")
    full_lb = leaderboard(results, task_metrics["task_id"].tolist())
    rng = np.random.default_rng(random_state)
    rows = []
    chosen_rows = []
    for k in subset_sizes:
        k = min(k, len(task_metrics))
        methods: dict[str, list[str]] = {}
        methods["passrate_median"] = select_passrate_median(task_metrics, k)
        methods["mid_range_30_70"] = select_mid_range_30_70(task_metrics, k)
        methods["structure_kcenter"] = select_kcenter(task_metrics, k)
        methods["hybrid_structure_difficulty"] = select_hybrid_structure_difficulty(task_metrics, k)
        official = load_official_subset(official_subset_path, task_metrics, k=None)
        if official and len(official) >= 2:
            methods["official_subset"] = official[:k] if len(official) >= k else official
        for method, ids in methods.items():
            sub_lb = leaderboard(results, ids)
            metrics = ranking_fidelity(full_lb, sub_lb, top_k=top_k)
            rows.append({"method": method, "subset_size": len(ids), "repeat": 0, **metrics})
            chosen_rows.extend({"method": method, "subset_size": len(ids), "task_id": tid} for tid in ids)
        for rep in range(random_repeats):
            for method, ids in {
                "random": select_random(task_metrics, k, rng),
                "benchmark_balanced_random": select_benchmark_balanced_random(task_metrics, k, rng),
                "difficulty_stratified_random": select_difficulty_stratified(task_metrics, k, rng),
            }.items():
                sub_lb = leaderboard(results, ids)
                metrics = ranking_fidelity(full_lb, sub_lb, top_k=top_k)
                rows.append({"method": method, "subset_size": len(ids), "repeat": rep, **metrics})
    return pd.DataFrame(rows), pd.DataFrame(chosen_rows), full_lb
