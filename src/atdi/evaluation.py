from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_SEED = 20260519
DEFAULT_OUTER_SEEDS = (20260519, 20260520, 20260521)


def stable_seed(label: str, base_seed: int = DEFAULT_SEED) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def exact_top_fraction_labels(
    values: Iterable[float],
    task_ids: Iterable[str],
    fraction: float = 0.25,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Select exactly ceil(fraction * n) highest values.

    Ties are broken deterministically by ascending task ID.
    """
    y = np.asarray(list(values), dtype=float)
    ids = np.asarray([str(value) for value in task_ids], dtype=object)
    if len(y) != len(ids) or len(y) == 0:
        raise ValueError("values and task_ids must have the same non-zero length")
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between zero and one")
    n_positive = int(math.ceil(fraction * len(y)))
    safe_y = np.where(np.isfinite(y), y, -np.inf)
    order = np.lexsort((ids, -safe_y))
    labels = np.zeros(len(y), dtype=int)
    labels[order[:n_positive]] = 1
    boundary_index = order[n_positive - 1]
    boundary_value = float(y[boundary_index])
    tied_at_boundary = int(np.sum(np.isclose(y, boundary_value, equal_nan=False)))
    return labels, {
        "n": int(len(y)),
        "n_positive": n_positive,
        "prevalence": float(n_positive / len(y)),
        "fraction_requested": float(fraction),
        "boundary_value": boundary_value,
        "boundary_task_id": str(ids[boundary_index]),
        "n_tied_at_boundary": tied_at_boundary,
        "tie_break": "failure_desc_then_task_id_asc",
    }


def raw_auc(y_true: Iterable[int], score: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=int)
    s = np.asarray(list(score), dtype=float)
    if len(np.unique(y)) < 2 or len(s) != len(y) or np.nanstd(s) == 0:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> float:
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    if len(x_arr) != len(y_arr):
        return float("nan")
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    if (
        len(x_arr) < 3
        or np.unique(x_arr).size < 2
        or np.unique(y_arr).size < 2
    ):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(x_arr, y_arr).correlation)


def rmse(y_true: Iterable[float], prediction: Iterable[float]) -> float:
    return float(np.sqrt(mean_squared_error(y_true, prediction)))


def bootstrap_metric_ci(
    y_true: Iterable[float],
    score: Iterable[float],
    metric: str,
    n_resamples: int = 2000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    y = np.asarray(list(y_true))
    s = np.asarray(list(score), dtype=float)
    if len(y) != len(s) or len(y) < 3:
        return float("nan"), float("nan"), float("nan")

    def evaluate(indices: np.ndarray) -> float:
        if metric == "auroc":
            return raw_auc(y[indices], s[indices])
        if metric == "spearman":
            return safe_spearman(y[indices], s[indices])
        raise ValueError(f"unsupported metric: {metric}")

    full = evaluate(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(y), size=len(y))
        value = evaluate(indices)
        if np.isfinite(value):
            samples.append(value)
    if not samples:
        return full, float("nan"), float("nan")
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return full, float(lo), float(hi)


def random_score_control(
    y_binary: Iterable[int],
    y_continuous: Iterable[float],
    n_draws: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, float]]:
    hard = np.asarray(list(y_binary), dtype=int)
    failure = np.asarray(list(y_continuous), dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(n_draws):
        score = rng.normal(size=len(hard))
        rows.append(
            {
                "draw": draw,
                "auroc": raw_auc(hard, score),
                "spearman": safe_spearman(score, failure),
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "n_draws": int(n_draws),
        "auroc_mean": float(frame["auroc"].mean()),
        "auroc_lo": float(frame["auroc"].quantile(0.025)),
        "auroc_hi": float(frame["auroc"].quantile(0.975)),
        "spearman_mean": float(frame["spearman"].mean()),
        "spearman_lo": float(frame["spearman"].quantile(0.025)),
        "spearman_hi": float(frame["spearman"].quantile(0.975)),
        "theoretical_auroc": 0.5,
    }
    return frame, summary


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: Any


def _structural_candidates(target: str, seed: int) -> list[Candidate]:
    if target == "regression":
        candidates = [
            Candidate(
                f"ridge_alpha_{alpha:g}",
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
            )
            for alpha in (0.1, 1.0, 10.0, 100.0)
        ]
        candidates.extend(
            Candidate(
                f"rf_leaf_{leaf}_features_{features}",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=leaf,
                    max_features=features,
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
            for leaf in (1, 3, 5)
            for features in ("sqrt", 1.0)
        )
        candidates.extend(
            Candidate(
                f"gb_lr_{learning_rate:g}_depth_{depth}",
                GradientBoostingRegressor(
                    n_estimators=150,
                    learning_rate=learning_rate,
                    max_depth=depth,
                    random_state=seed,
                ),
            )
            for learning_rate in (0.03, 0.1)
            for depth in (2, 3)
        )
        return candidates
    candidates = [
        Candidate(
            f"logistic_c_{c:g}",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        )
        for c in (0.1, 1.0, 10.0)
    ]
    candidates.extend(
        Candidate(
            f"rf_leaf_{leaf}_features_{features}",
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=leaf,
                max_features=features,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        )
        for leaf in (1, 3, 5)
        for features in ("sqrt", 1.0)
    )
    candidates.extend(
        Candidate(
            f"gb_lr_{learning_rate:g}_depth_{depth}",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=learning_rate,
                max_depth=depth,
                random_state=seed,
            ),
        )
        for learning_rate in (0.03, 0.1)
        for depth in (2, 3)
    )
    return candidates


def _text_candidates(target: str, seed: int) -> list[Candidate]:
    vectorizer = lambda: TfidfVectorizer(  # noqa: E731
        max_features=8000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    if target == "regression":
        return [
            Candidate(
                f"tfidf_ridge_alpha_{alpha:g}",
                make_pipeline(vectorizer(), Ridge(alpha=alpha)),
            )
            for alpha in (0.1, 1.0, 10.0, 100.0)
        ]
    return [
        Candidate(
            f"tfidf_logistic_c_{c:g}",
            make_pipeline(
                vectorizer(),
                LogisticRegression(
                    C=c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        )
        for c in (0.1, 1.0, 10.0)
    ]


def _combined_candidates(
    target: str,
    seed: int,
    numeric_columns: list[str],
) -> list[Candidate]:
    def preprocess() -> ColumnTransformer:
        return ColumnTransformer(
            [
                (
                    "text",
                    TfidfVectorizer(
                        max_features=8000,
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                    ),
                    "task_description",
                ),
                ("numeric", StandardScaler(), numeric_columns),
            ]
        )

    if target == "regression":
        return [
            Candidate(
                f"text_structure_ridge_alpha_{alpha:g}",
                make_pipeline(preprocess(), Ridge(alpha=alpha)),
            )
            for alpha in (0.1, 1.0, 10.0, 100.0)
        ]
    return [
        Candidate(
            f"text_structure_logistic_c_{c:g}",
            make_pipeline(
                preprocess(),
                LogisticRegression(
                    C=c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        )
        for c in (0.1, 1.0, 10.0)
    ]


def _metadata_candidates(
    target: str,
    seed: int,
    metadata_columns: list[str],
) -> list[Candidate]:
    def preprocess() -> ColumnTransformer:
        return ColumnTransformer(
            [("metadata", OneHotEncoder(handle_unknown="ignore"), metadata_columns)]
        )

    if target == "regression":
        return [
            Candidate(
                f"metadata_ridge_alpha_{alpha:g}",
                make_pipeline(preprocess(), Ridge(alpha=alpha)),
            )
            for alpha in (0.1, 1.0, 10.0)
        ]
    return [
        Candidate(
            f"metadata_logistic_c_{c:g}",
            make_pipeline(
                preprocess(),
                LogisticRegression(
                    C=c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        )
        for c in (0.1, 1.0, 10.0)
    ]


def _embedding_candidates(target: str, seed: int) -> list[Candidate]:
    """Linear probes for frozen dense semantic representations."""
    if target == "regression":
        return [
            Candidate(
                f"embedding_ridge_alpha_{alpha:g}",
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
            )
            for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0)
        ]
    return [
        Candidate(
            f"embedding_logistic_c_{c:g}",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        )
        for c in (0.01, 0.1, 1.0, 10.0)
    ]


def build_candidates(
    modality: str,
    target: str,
    seed: int,
    numeric_columns: list[str] | None = None,
    metadata_columns: list[str] | None = None,
) -> list[Candidate]:
    if modality == "structural":
        return _structural_candidates(target, seed)
    if modality == "text":
        return _text_candidates(target, seed)
    if modality == "combined":
        return _combined_candidates(target, seed, numeric_columns or [])
    if modality == "metadata":
        return _metadata_candidates(target, seed, metadata_columns or [])
    if modality in {"embedding", "embedding_structural"}:
        return _embedding_candidates(target, seed)
    raise ValueError(f"unsupported modality: {modality}")


def _take_rows(values: Any, indices: np.ndarray) -> Any:
    if hasattr(values, "iloc"):
        return values.iloc[indices]
    return np.asarray(values)[indices]


def _make_cv(
    target: str,
    y: np.ndarray,
    seed: int,
    n_splits: int,
    groups: np.ndarray | None = None,
):
    if groups is not None:
        n_groups = int(np.unique(groups).size)
        if n_groups < 2:
            raise ValueError("group-aware CV requires at least two unique groups")
        splits = min(n_splits, n_groups)
        if target == "classification":
            return StratifiedGroupKFold(
                n_splits=splits,
                shuffle=True,
                random_state=seed,
            )
        return GroupKFold(
            n_splits=splits,
            shuffle=True,
            random_state=seed,
        )
    if target == "classification":
        min_class = int(np.bincount(y.astype(int)).min())
        splits = max(2, min(n_splits, min_class))
        return StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    return KFold(n_splits=min(n_splits, len(y)), shuffle=True, random_state=seed)


def select_candidate(
    candidates: list[Candidate],
    X_train: Any,
    y_train: np.ndarray,
    target: str,
    seed: int,
    inner_splits: int = 3,
    groups: Iterable[str] | None = None,
) -> tuple[Candidate, pd.DataFrame]:
    group_array = (
        np.asarray([str(value) for value in groups], dtype=object)
        if groups is not None
        else None
    )
    if group_array is not None and len(group_array) != len(y_train):
        raise ValueError("inner groups must align with y_train")
    cv = _make_cv(target, y_train, seed, inner_splits, group_array)
    # Group-held-out classification folds can contain a single class in the
    # validation partition even when the training partition contains both.
    # Brier loss remains a proper inner-loop selection rule in that setting;
    # direction-preserving AUROC is reserved for the aggregated outer result.
    scoring = (
        "neg_brier_score"
        if target == "classification"
        else "neg_root_mean_squared_error"
    )
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for candidate in candidates:
            try:
                scores = cross_val_score(
                    clone(candidate.estimator),
                    X_train,
                    y_train,
                    cv=cv,
                    groups=group_array,
                    scoring=scoring,
                    n_jobs=1,
                    error_score=np.nan,
                )
                mean_score = float(np.nanmean(scores))
                std_score = float(np.nanstd(scores))
            except Exception:
                mean_score = float("-inf")
                std_score = float("nan")
            rows.append(
                {
                    "candidate": candidate.name,
                    "inner_score_mean": mean_score,
                    "inner_score_std": std_score,
                }
            )
    scores_frame = pd.DataFrame(rows).sort_values(
        ["inner_score_mean", "candidate"],
        ascending=[False, True],
    )
    selected_name = str(scores_frame.iloc[0]["candidate"])
    selected = next(candidate for candidate in candidates if candidate.name == selected_name)
    return selected, scores_frame


def nested_oof_predictions(
    X: Any,
    y: Iterable[float],
    task_ids: Iterable[str],
    modality: str,
    target: str,
    numeric_columns: list[str] | None = None,
    metadata_columns: list[str] | None = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    seeds: tuple[int, ...] = DEFAULT_OUTER_SEEDS,
    groups: Iterable[str] | None = None,
    group_strategy: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_arr = np.asarray(list(y), dtype=float if target == "regression" else int)
    ids = np.asarray([str(value) for value in task_ids], dtype=object)
    groups_arr = (
        np.asarray([str(value) for value in groups], dtype=object)
        if groups is not None
        else None
    )
    if groups_arr is not None and len(groups_arr) != len(y_arr):
        raise ValueError("groups must align with y and task_ids")
    split_protocol = "group_heldout" if groups_arr is not None else "random_task"
    strategy = group_strategy or ("unspecified_group" if groups_arr is not None else "none")
    prediction_rows = []
    metric_rows = []
    selection_rows = []

    for seed in seeds:
        outer = _make_cv(target, y_arr, seed, outer_splits, groups_arr)
        predictions = np.full(len(y_arr), np.nan, dtype=float)
        split_arg = y_arr if target == "classification" else None
        for fold, (train_index, test_index) in enumerate(
            outer.split(np.arange(len(y_arr)), split_arg, groups_arr)
        ):
            X_train = _take_rows(X, train_index)
            X_test = _take_rows(X, test_index)
            y_train = y_arr[train_index]
            train_groups = groups_arr[train_index] if groups_arr is not None else None
            test_groups = groups_arr[test_index] if groups_arr is not None else None
            group_overlap = (
                set(train_groups.tolist()).intersection(test_groups.tolist())
                if groups_arr is not None
                else set()
            )
            if group_overlap:
                raise AssertionError(
                    f"group leakage in outer fold {fold}: {sorted(group_overlap)[:5]}"
                )
            candidates = build_candidates(
                modality,
                target,
                seed + fold,
                numeric_columns=numeric_columns,
                metadata_columns=metadata_columns,
            )
            selected, inner_scores = select_candidate(
                candidates,
                X_train,
                y_train,
                target,
                seed=seed + fold,
                inner_splits=inner_splits,
                groups=train_groups,
            )
            model = clone(selected.estimator)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)
                if target == "classification":
                    predictions[test_index] = model.predict_proba(X_test)[:, 1]
                else:
                    predictions[test_index] = model.predict(X_test)
            best_inner = inner_scores.iloc[0]
            selection_rows.append(
                {
                    "modality": modality,
                    "target": target,
                    "split_protocol": split_protocol,
                    "group_strategy": strategy,
                    "seed": seed,
                    "outer_fold": fold,
                    "selected_candidate": selected.name,
                    "inner_selection_metric": (
                        "neg_brier_score"
                        if target == "classification"
                        else "neg_root_mean_squared_error"
                    ),
                    "inner_score_mean": float(best_inner["inner_score_mean"]),
                    "inner_score_std": float(best_inner["inner_score_std"]),
                    "n_train": int(len(train_index)),
                    "n_test": int(len(test_index)),
                    "n_train_groups": (
                        int(np.unique(train_groups).size)
                        if train_groups is not None
                        else np.nan
                    ),
                    "n_test_groups": (
                        int(np.unique(test_groups).size)
                        if test_groups is not None
                        else np.nan
                    ),
                    "group_overlap": int(len(group_overlap)),
                }
            )
        for row_index, (task_id, observed, predicted) in enumerate(
            zip(ids, y_arr, predictions)
        ):
            prediction_rows.append(
                {
                    "task_id": task_id,
                    "group": (
                        str(groups_arr[row_index])
                        if groups_arr is not None
                        else ""
                    ),
                    "modality": modality,
                    "target": target,
                    "split_protocol": split_protocol,
                    "group_strategy": strategy,
                    "seed": seed,
                    "observed": float(observed),
                    "prediction": float(predicted),
                }
            )
        if target == "classification":
            metric_rows.append(
                {
                    "modality": modality,
                    "target": target,
                    "split_protocol": split_protocol,
                    "group_strategy": strategy,
                    "seed": seed,
                    "auroc": raw_auc(y_arr.astype(int), predictions),
                    "r2": np.nan,
                    "rmse": np.nan,
                    "spearman": safe_spearman(predictions, y_arr),
                }
            )
        else:
            metric_rows.append(
                {
                    "modality": modality,
                    "target": target,
                    "split_protocol": split_protocol,
                    "group_strategy": strategy,
                    "seed": seed,
                    "auroc": np.nan,
                    "r2": float(r2_score(y_arr, predictions)),
                    "rmse": rmse(y_arr, predictions),
                    "spearman": safe_spearman(predictions, y_arr),
                }
            )
    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(metric_rows),
        pd.DataFrame(selection_rows),
    )


def heldout_permutation_importance(
    X: pd.DataFrame,
    y: Iterable[float],
    feature_names: list[str],
    outer_splits: int = 5,
    inner_splits: int = 3,
    seeds: tuple[int, ...] = DEFAULT_OUTER_SEEDS,
    n_repeats: int = 10,
) -> pd.DataFrame:
    y_arr = np.asarray(list(y), dtype=float)
    rows = []
    for seed in seeds:
        outer = KFold(n_splits=min(outer_splits, len(y_arr)), shuffle=True, random_state=seed)
        for fold, (train_index, test_index) in enumerate(outer.split(X)):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y_arr[train_index], y_arr[test_index]
            selected, _ = select_candidate(
                build_candidates("structural", "regression", seed + fold),
                X_train,
                y_train,
                "regression",
                seed=seed + fold,
                inner_splits=inner_splits,
            )
            model = clone(selected.estimator)
            model.fit(X_train, y_train)
            result = permutation_importance(
                model,
                X_test,
                y_test,
                scoring="neg_root_mean_squared_error",
                n_repeats=n_repeats,
                random_state=seed + fold,
                n_jobs=1,
            )
            for feature, mean_value, std_value in zip(
                feature_names,
                result.importances_mean,
                result.importances_std,
            ):
                rows.append(
                    {
                        "seed": seed,
                        "outer_fold": fold,
                        "selected_candidate": selected.name,
                        "feature": feature,
                        "heldout_rmse_increase_mean": float(mean_value),
                        "heldout_rmse_increase_std": float(std_value),
                        "n_test": int(len(test_index)),
                    }
                )
    return pd.DataFrame(rows)
