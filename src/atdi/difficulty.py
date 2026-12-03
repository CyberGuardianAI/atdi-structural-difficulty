from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {
    "instruction_length_tokens": 0.04,
    "num_constraints": 0.09,
    "num_tools": 0.07,
    "num_write_tools": 0.04,
    "read_write_ratio": 0.03,
    "min_required_steps": 0.13,
    "dependency_depth": 0.15,
    "branching_factor": 0.08,
    "memory_items": 0.09,
    "observability_gap": 0.07,
    "source_sink_paths": 0.07,
    "safety_exposure": 0.08,
    "irreversible_actions": 0.03,
    "requires_arithmetic": 0.03,
    "requires_retrieval": 0.03,
    "requires_long_context": 0.05,
    "tool_dependency_load": 0.06,
    "state_burden": 0.06,
    "search_burden": 0.08,
}


def robust_scale(s: pd.Series, q_low: float = 0.05, q_high: float = 0.95) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo = float(s.quantile(q_low))
    hi = float(s.quantile(q_high))
    if hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return ((s.clip(lo, hi) - lo) / (hi - lo)).clip(0.0, 1.0)


def weighted_quantile(
    values: pd.Series | np.ndarray,
    quantile: float,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> float:
    """Return a deterministic weighted quantile for finite numeric values."""
    x = np.asarray(values, dtype=float)
    mask = np.isfinite(x)
    x = x[mask]
    if len(x) == 0:
        return 0.0
    if sample_weight is None:
        return float(np.quantile(x, quantile))
    w = np.asarray(sample_weight, dtype=float)[mask]
    valid = np.isfinite(w) & (w > 0)
    x, w = x[valid], w[valid]
    if len(x) == 0:
        return 0.0
    order = np.argsort(x, kind="mergesort")
    x, w = x[order], w[order]
    centers = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(float(quantile), centers, x, left=x[0], right=x[-1]))


def fit_robust_scale_params(
    features: pd.DataFrame,
    columns: list[str] | None = None,
    q_low: float = 0.05,
    q_high: float = 0.95,
    mode: str = "task_weighted",
    benchmark_col: str = "benchmark",
) -> dict[str, dict[str, float]]:
    """Fit reusable robust-scaling parameters without outcome labels.

    ``task_weighted`` gives every canonical task equal weight.
    ``benchmark_balanced`` gives every benchmark equal total weight.
    """
    if mode not in {"task_weighted", "benchmark_balanced"}:
        raise ValueError(f"unsupported scaling mode: {mode}")
    columns = columns or list(DEFAULT_WEIGHTS) + ["has_confirmation"]
    sample_weight = None
    if mode == "benchmark_balanced":
        if benchmark_col not in features:
            raise ValueError(f"missing benchmark column: {benchmark_col}")
        counts = features[benchmark_col].astype(str).value_counts()
        sample_weight = features[benchmark_col].astype(str).map(
            lambda value: 1.0 / float(counts[value])
        ).to_numpy(float)
    params: dict[str, dict[str, float]] = {}
    for col in columns:
        if col not in features:
            continue
        values = pd.to_numeric(features[col], errors="coerce").fillna(0.0).to_numpy(float)
        lo = weighted_quantile(values, q_low, sample_weight)
        hi = weighted_quantile(values, q_high, sample_weight)
        params[col] = {
            "lo": float(lo),
            "hi": float(hi),
            "q_low": float(q_low),
            "q_high": float(q_high),
            "mode": mode,
        }
    return params


def scale_with_params(
    s: pd.Series,
    params: dict[str, float],
) -> pd.Series:
    values = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo, hi = float(params["lo"]), float(params["hi"])
    if hi <= lo:
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    return ((values.clip(lo, hi) - lo) / (hi - lo)).clip(0.0, 1.0)


def add_atdi_with_scale(
    features: pd.DataFrame,
    scale_params: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Score tasks with scale parameters fitted on an explicit reference pool."""
    weights = weights or DEFAULT_WEIGHTS
    df = features.copy()
    score = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    total = 0.0
    for col, w in weights.items():
        if col in df.columns and col in scale_params:
            score += w * scale_with_params(df[col], scale_params[col])
            total += w
    if "has_confirmation" in df.columns and "has_confirmation" in scale_params:
        score += 0.035 * (
            1.0 - scale_with_params(df["has_confirmation"], scale_params["has_confirmation"])
        )
        total += 0.035
    df["atdi_score"] = (100.0 * score / max(total, 1e-9)).round(3)
    bins = [-1, 35, 55, 75, 101]
    labels = ["easy", "medium", "hard", "extreme"]
    df["difficulty_bin"] = pd.cut(df["atdi_score"], bins=bins, labels=labels, include_lowest=True)
    return df


def add_atdi(features: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    params = fit_robust_scale_params(features, mode="task_weighted")
    return add_atdi_with_scale(features, params, weights=weights)


def add_unweighted_atdi(features: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    if not feature_cols:
        return pd.Series(np.zeros(len(features)), index=features.index)
    scaled = [robust_scale(features[c]) for c in feature_cols if c in features]
    if not scaled:
        return pd.Series(np.zeros(len(features)), index=features.index)
    return (100 * pd.concat(scaled, axis=1).mean(axis=1)).round(3)
