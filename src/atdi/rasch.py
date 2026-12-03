from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True)
class RaschFit:
    task_parameters: pd.DataFrame
    run_parameters: pd.DataFrame
    diagnostics: dict[str, float | int | str | bool]


def fit_rasch(
    outcomes: pd.DataFrame,
    task_col: str = "task_id",
    run_col: str = "model",
    success_col: str = "success",
    l2: float = 1e-4,
    max_iter: int = 2000,
) -> RaschFit:
    """Fit a one-parameter task/run model to observed outcome cells.

    The Bernoulli cross-entropy accepts fractional responses in [0, 1], which
    provides a documented quasi-binomial sensitivity analysis for public
    leaderboards that report per-task trial averages.
    """
    required = {task_col, run_col, success_col}
    missing = required.difference(outcomes)
    if missing:
        raise KeyError(f"missing Rasch columns: {sorted(missing)}")

    frame = outcomes[[task_col, run_col, success_col]].dropna().copy()
    frame[task_col] = frame[task_col].astype(str)
    frame[run_col] = frame[run_col].astype(str)
    frame[success_col] = pd.to_numeric(frame[success_col], errors="coerce")
    frame = frame.dropna(subset=[success_col])
    if frame.empty:
        raise ValueError("no observed outcome cells")
    if not frame[success_col].between(0.0, 1.0).all():
        raise ValueError("success values must lie in [0, 1]")

    task_codes, task_levels = pd.factorize(frame[task_col], sort=True)
    run_codes, run_levels = pd.factorize(frame[run_col], sort=True)
    y = frame[success_col].to_numpy(float)
    n_tasks = len(task_levels)
    n_runs = len(run_levels)

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        ability = parameters[:n_runs]
        difficulty = parameters[n_runs:]
        eta = ability[run_codes] - difficulty[task_codes]
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        loss += 0.5 * l2 * float(np.dot(parameters, parameters))
        residual = expit(eta) - y
        grad_ability = np.bincount(
            run_codes,
            weights=residual,
            minlength=n_runs,
        )
        grad_difficulty = -np.bincount(
            task_codes,
            weights=residual,
            minlength=n_tasks,
        )
        gradient = np.concatenate([grad_ability, grad_difficulty])
        gradient += l2 * parameters
        return loss, gradient

    initial = np.zeros(n_runs + n_tasks, dtype=float)
    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-7},
    )
    parameters = np.asarray(result.x, dtype=float)
    ability = parameters[:n_runs]
    difficulty = parameters[n_runs:]

    center = float(np.mean(ability))
    ability = ability - center
    difficulty = difficulty - center
    eta = ability[run_codes] - difficulty[task_codes]
    predicted = expit(eta)
    eps = np.finfo(float).eps
    log_loss = float(
        -np.mean(
            y * np.log(np.clip(predicted, eps, 1.0))
            + (1.0 - y) * np.log(np.clip(1.0 - predicted, eps, 1.0))
        )
    )

    task_counts = np.bincount(task_codes, minlength=n_tasks)
    run_counts = np.bincount(run_codes, minlength=n_runs)
    task_table = pd.DataFrame(
        {
            "task_id": task_levels.astype(str),
            "rasch_difficulty": difficulty,
            "observed_run_count": task_counts,
        }
    )
    task_std = float(task_table["rasch_difficulty"].std(ddof=0))
    task_table["rasch_difficulty_z"] = (
        (task_table["rasch_difficulty"] - task_table["rasch_difficulty"].mean())
        / task_std
        if task_std > 0
        else 0.0
    )
    run_table = pd.DataFrame(
        {
            "model": run_levels.astype(str),
            "rasch_ability": ability,
            "observed_task_count": run_counts,
        }
    )
    diagnostics: dict[str, float | int | str | bool] = {
        "converged": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_message": str(result.message),
        "iterations": int(result.nit),
        "n_tasks": int(n_tasks),
        "n_runs": int(n_runs),
        "n_observed_cells": int(len(frame)),
        "fractional_response_cells": int(
            np.sum(~np.isclose(y, 0.0) & ~np.isclose(y, 1.0))
        ),
        "l2": float(l2),
        "mean_log_loss": log_loss,
        "max_abs_gradient": float(np.max(np.abs(result.jac))),
    }
    return RaschFit(task_table, run_table, diagnostics)
