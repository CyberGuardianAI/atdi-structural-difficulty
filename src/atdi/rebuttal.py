from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NoiseCeilingEstimate:
    n_tasks: int
    observed_rate_variance: float
    mean_sampling_variance: float
    latent_rate_variance: float
    r2_ceiling: float


def task_rate_statistics(
    outcomes: pd.DataFrame,
    task_col: str = "task_id",
    outcome_col: str = "success",
) -> pd.DataFrame:
    """Aggregate repeated bounded outcomes and estimate each mean's variance."""
    required = {task_col, outcome_col}
    missing = required.difference(outcomes.columns)
    if missing:
        raise ValueError(f"Missing outcome columns: {sorted(missing)}")

    frame = outcomes[[task_col, outcome_col]].copy()
    frame[outcome_col] = pd.to_numeric(frame[outcome_col], errors="coerce")
    frame = frame.dropna(subset=[task_col, outcome_col])
    if frame.empty:
        raise ValueError("No finite outcomes")
    if not frame[outcome_col].between(0.0, 1.0).all():
        raise ValueError("Outcomes must lie in [0, 1]")

    rows = []
    for task_id, group in frame.groupby(task_col, sort=True):
        values = 1.0 - group[outcome_col].to_numpy(float)
        n_observed = int(len(values))
        within_variance = (
            float(np.var(values, ddof=1)) if n_observed > 1 else float("nan")
        )
        rows.append(
            {
                "task_id": str(task_id),
                "n_observed": n_observed,
                "failure_rate": float(np.mean(values)),
                "failure_sum": float(np.sum(values)),
                "binary_outcomes": bool(np.isin(values, [0.0, 1.0]).all()),
                "within_run_variance": within_variance,
                "sampling_variance_of_mean": (
                    within_variance / n_observed
                    if n_observed > 1
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def jeffreys_binomial_noise_ceiling(
    task_rates: pd.DataFrame,
) -> NoiseCeilingEstimate:
    """Return an all-task binomial ceiling using a Jeffreys posterior.

    This sensitivity estimate remains defined for one-observation tasks and
    avoids assigning zero uncertainty to all-success or all-failure tasks.
    It is only valid when every underlying outcome is binary.
    """
    if not task_rates["binary_outcomes"].all():
        raise ValueError("Jeffreys binomial ceiling requires binary outcomes")
    rates = task_rates["failure_rate"].to_numpy(float)
    counts = task_rates["n_observed"].to_numpy(float)
    failures = task_rates["failure_sum"].to_numpy(float)
    alpha = failures + 0.5
    beta = counts - failures + 0.5
    expected_p_one_minus_p = (alpha * beta) / (
        (alpha + beta) * (alpha + beta + 1.0)
    )
    sampling = expected_p_one_minus_p / counts
    observed_variance = float(np.var(rates, ddof=1))
    mean_sampling_variance = float(np.mean(sampling))
    latent_variance = max(0.0, observed_variance - mean_sampling_variance)
    ceiling = (
        float(np.clip(latent_variance / observed_variance, 0.0, 1.0))
        if observed_variance > 0
        else float("nan")
    )
    return NoiseCeilingEstimate(
        n_tasks=int(len(rates)),
        observed_rate_variance=observed_variance,
        mean_sampling_variance=mean_sampling_variance,
        latent_rate_variance=latent_variance,
        r2_ceiling=ceiling,
    )


def noise_ceiling_from_task_rates(task_rates: pd.DataFrame) -> NoiseCeilingEstimate:
    """Estimate reliability of repeated-run task means.

    The estimate is the fraction of observed between-task variance remaining
    after subtracting mean within-task sampling variance. It is an empirical
    repeat-measurement ceiling, not a theoretical ceiling on task difficulty.
    """
    rates = pd.to_numeric(task_rates["failure_rate"], errors="coerce")
    sampling = pd.to_numeric(
        task_rates["sampling_variance_of_mean"], errors="coerce"
    )
    valid = rates.notna() & sampling.notna()
    rates = rates[valid].to_numpy(float)
    sampling = sampling[valid].to_numpy(float)
    if len(rates) < 2:
        return NoiseCeilingEstimate(
            n_tasks=int(len(rates)),
            observed_rate_variance=float("nan"),
            mean_sampling_variance=float("nan"),
            latent_rate_variance=float("nan"),
            r2_ceiling=float("nan"),
        )
    observed_variance = float(np.var(rates, ddof=1))
    mean_sampling_variance = float(np.mean(sampling))
    latent_variance = max(0.0, observed_variance - mean_sampling_variance)
    ceiling = (
        float(np.clip(latent_variance / observed_variance, 0.0, 1.0))
        if observed_variance > 0
        else float("nan")
    )
    return NoiseCeilingEstimate(
        n_tasks=int(len(rates)),
        observed_rate_variance=observed_variance,
        mean_sampling_variance=mean_sampling_variance,
        latent_rate_variance=latent_variance,
        r2_ceiling=ceiling,
    )


def bootstrap_noise_ceiling(
    task_rates: pd.DataFrame,
    n_resamples: int = 2000,
    seed: int = 20261024,
) -> tuple[float, float]:
    valid = task_rates[
        task_rates["failure_rate"].notna()
        & task_rates["sampling_variance_of_mean"].notna()
    ].reset_index(drop=True)
    if len(valid) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(valid), size=len(valid))
        estimate = noise_ceiling_from_task_rates(valid.iloc[indices])
        if np.isfinite(estimate.r2_ceiling):
            values.append(estimate.r2_ceiling)
    if not values:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def binary_entropy_bits(prevalence: float) -> float:
    p = float(np.clip(prevalence, 1e-12, 1.0 - 1e-12))
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def bernoulli_cross_entropy_bits(
    observed_rate: Iterable[float],
    prediction: Iterable[float],
    weight: Iterable[float] | None = None,
) -> float:
    y = np.asarray(list(observed_rate), dtype=float)
    p = np.clip(np.asarray(list(prediction), dtype=float), 1e-12, 1.0 - 1e-12)
    if len(y) != len(p):
        raise ValueError("observed_rate and prediction must align")
    loss = -(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p))
    if weight is None:
        return float(np.mean(loss))
    w = np.asarray(list(weight), dtype=float)
    if len(w) != len(y) or np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("weights must align, be non-negative, and sum above zero")
    return float(np.average(loss, weights=w))


def usable_information_bits(
    observed_rate: Iterable[float],
    prediction: Iterable[float],
    null_prediction: Iterable[float],
    weight: Iterable[float] | None = None,
) -> dict[str, float]:
    model_loss = bernoulli_cross_entropy_bits(observed_rate, prediction, weight)
    null_loss = bernoulli_cross_entropy_bits(
        observed_rate, null_prediction, weight
    )
    usable = null_loss - model_loss
    return {
        "null_cross_entropy_bits": null_loss,
        "model_cross_entropy_bits": model_loss,
        "usable_information_bits": usable,
        "fraction_of_null_entropy_recovered": (
            usable / null_loss if null_loss > 0 else float("nan")
        ),
    }
