from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .features import feature_matrix


def coverage_table(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bench, g in features.groupby("benchmark"):
        bins = g["difficulty_bin"].astype(str).value_counts().to_dict() if "difficulty_bin" in g else {}
        rows.append({
            "benchmark": bench,
            "n_tasks": len(g),
            "n_domains": g["domain"].nunique() if "domain" in g else np.nan,
            "n_families": g["task_family"].nunique() if "task_family" in g else np.nan,
            "mean_atdi": float(g["atdi_score"].mean()) if "atdi_score" in g else np.nan,
            "median_atdi": float(g["atdi_score"].median()) if "atdi_score" in g else np.nan,
            "easy": int(bins.get("easy", 0)),
            "medium": int(bins.get("medium", 0)),
            "hard": int(bins.get("hard", 0)),
            "extreme": int(bins.get("extreme", 0)),
        })
    return pd.DataFrame(rows).sort_values("benchmark")


def feature_profile(features: pd.DataFrame) -> pd.DataFrame:
    x, cols = feature_matrix(features)
    if not cols:
        return pd.DataFrame()
    rows = []
    for bench, idx in features.groupby("benchmark").groups.items():
        row = {"benchmark": bench}
        for c in cols:
            row[c] = float(pd.to_numeric(features.loc[idx, c], errors="coerce").fillna(0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_and_redundancy(features: pd.DataFrame, n_clusters: int | None = None, random_state: int = 20260519) -> pd.DataFrame:
    x, cols = feature_matrix(features)
    if len(features) == 0:
        return pd.DataFrame()
    x_scaled = StandardScaler().fit_transform(x) if len(cols) else np.zeros((len(features), 1))
    if n_clusters is None:
        n_clusters = max(2, min(50, int(np.sqrt(len(features) / 2))))
    n_clusters = min(n_clusters, len(features))
    if len(features) > 10000:
        labels = MiniBatchKMeans(
            n_clusters=n_clusters,
            n_init=10,
            random_state=random_state,
            batch_size=4096,
        ).fit_predict(x_scaled)
    else:
        labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit_predict(x_scaled)
    out = features[["task_id", "benchmark", "domain", "task_family", "atdi_score", "difficulty_bin"]].copy()
    out["cluster_id"] = labels
    if len(features) > 1:
        distances, _ = NearestNeighbors(n_neighbors=2).fit(x_scaled).kneighbors(x_scaled)
        out["nearest_neighbor_distance"] = distances[:, 1]
    else:
        out["nearest_neighbor_distance"] = np.nan
    cluster_sizes = out["cluster_id"].value_counts().to_dict()
    out["cluster_size"] = out["cluster_id"].map(cluster_sizes)
    out["redundancy_flag"] = (out["nearest_neighbor_distance"] < out["nearest_neighbor_distance"].quantile(0.10)).astype(int)
    return out


def data_manifest(tasks_by_dataset: dict[str, pd.DataFrame], package_versions: dict[str, str] | None = None) -> dict:
    manifest = {"datasets": {}, "package_versions": package_versions or {}}
    for name, df in tasks_by_dataset.items():
        manifest["datasets"][name] = {
            "rows": int(len(df)),
            "unique_task_id": int(df["task_id"].nunique()) if "task_id" in df else None,
            "benchmark_values": sorted(map(str, df["benchmark"].unique())) if "benchmark" in df else [],
            "domains": int(df["domain"].nunique()) if "domain" in df else None,
            "families": int(df["task_family"].nunique()) if "task_family" in df else None,
        }
    return manifest
