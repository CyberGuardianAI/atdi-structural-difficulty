from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from .difficulty import add_unweighted_atdi
from .evaluation import exact_top_fraction_labels
from .features import NUMERIC_FEATURES, feature_matrix


def aggregate_task_outcomes(results: pd.DataFrame) -> pd.DataFrame:
    out = results.copy()
    out["success"] = pd.to_numeric(out["success"], errors="coerce").fillna(0).astype(float)
    tm = out.groupby("task_id").agg(
        mean_success=("success", "mean"),
        n_models=("model", "nunique"),
        n_runs=("success", "count"),
    ).reset_index()
    tm["failure_rate"] = 1.0 - tm["mean_success"]
    return tm


def _safe_spearman(x, y):
    try:
        r, _ = spearmanr(x, y)
        return float(r)
    except Exception:
        return np.nan


def _safe_kendall(x, y):
    try:
        r, _ = kendalltau(x, y)
        return float(r)
    except Exception:
        return np.nan


def _cv_regression_score(X, y, model, n_splits=5, random_state=20260519):
    n = len(y)
    if n < 5:
        return {"cv_r2": np.nan, "cv_rmse": np.nan}
    cv = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=random_state)
    pred = cross_val_predict(model, X, y, cv=cv)
    return {"cv_r2": float(r2_score(y, pred)), "cv_rmse": float(mean_squared_error(y, pred, squared=False))}


def _cv_auc_score(X, y_binary, model, n_splits=5, random_state=20260519):
    y_binary = np.asarray(y_binary)
    if len(np.unique(y_binary)) < 2 or len(y_binary) < 10:
        return np.nan
    min_class = int(np.bincount(y_binary.astype(int)).min())
    if min_class < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=min(n_splits, min_class), shuffle=True, random_state=random_state)
    try:
        pred = cross_val_predict(model, X, y_binary, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y_binary, pred))
    except Exception:
        return np.nan


def outcome_prediction_baselines(features: pd.DataFrame, results: pd.DataFrame, random_state: int = 20260519) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare structural difficulty proxies and predictive baselines.

    Outputs:
      1) baseline_summary.csv: correlations/regression/classification metrics.
      2) task_metrics.csv: one row per task with outcome labels and ATDI.
    """
    task_out = aggregate_task_outcomes(results)
    df = features.merge(task_out, on="task_id", how="inner")
    if df.empty:
        raise ValueError("No overlap between features and results by task_id")
    hard, _ = exact_top_fraction_labels(df["failure_rate"], df["task_id"])
    df["hard_label"] = hard

    rows = []
    y = df["failure_rate"].to_numpy(dtype=float)
    yb = df["hard_label"].to_numpy(dtype=int)

    def add_scalar(name: str, score: pd.Series | np.ndarray):
        score = np.asarray(score, dtype=float)
        rows.append({
            "baseline": name,
            "input_type": "scalar_index",
            "n_tasks": len(df),
            "spearman_failure": _safe_spearman(score, y),
            "kendall_failure": _safe_kendall(score, y),
            "ridge_cv_r2": np.nan,
            "ridge_cv_rmse": np.nan,
            "rf_cv_r2": np.nan,
            "logit_hard_auc": np.nan,
            "rf_hard_auc": np.nan,
        })

    if "atdi_score" in df:
        add_scalar("full_atdi", df["atdi_score"])
    if "instruction_length_tokens" in df:
        add_scalar("length_only", df["instruction_length_tokens"])
    if "num_tools" in df:
        add_scalar("tool_count_only", df["num_tools"])
    if "min_required_steps" in df:
        add_scalar("step_count_only", df["min_required_steps"])

    x_all, cols_all = feature_matrix(df)
    no_safety = [c for c in cols_all if c not in {"safety_exposure", "num_untrusted_sources", "num_high_impact_sinks", "source_sink_paths"}]
    if cols_all:
        df["unweighted_atdi"] = add_unweighted_atdi(df, cols_all)
        add_scalar("unweighted_atdi", df["unweighted_atdi"])
        for name, X, kind in [
            ("structural_features_full", x_all, "numeric_features"),
            ("structural_features_no_safety", x_all[no_safety] if no_safety else x_all, "numeric_features"),
        ]:
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=-1)
            logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            r1 = _cv_regression_score(X, y, ridge, random_state=random_state)
            r2 = _cv_regression_score(X, y, rf, random_state=random_state)
            auc1 = _cv_auc_score(X, yb, logit, random_state=random_state)
            auc2 = _cv_auc_score(X, yb, RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=-1), random_state=random_state)
            rows.append({
                "baseline": name,
                "input_type": kind,
                "n_tasks": len(df),
                "spearman_failure": np.nan,
                "kendall_failure": np.nan,
                "ridge_cv_r2": r1["cv_r2"],
                "ridge_cv_rmse": r1["cv_rmse"],
                "rf_cv_r2": r2["cv_r2"],
                "logit_hard_auc": auc1,
                "rf_hard_auc": auc2,
            })

    # Metadata-only one-hot baseline.
    meta_cols = [c for c in ["benchmark", "domain", "task_family"] if c in df]
    if meta_cols:
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), meta_cols)])
        ridge = make_pipeline(pre, Ridge(alpha=1.0))
        rf = make_pipeline(pre, RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=-1))
        logit = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
        r1 = _cv_regression_score(df[meta_cols], y, ridge, random_state=random_state)
        r2 = _cv_regression_score(df[meta_cols], y, rf, random_state=random_state)
        auc1 = _cv_auc_score(df[meta_cols], yb, logit, random_state=random_state)
        rows.append({
            "baseline": "metadata_only",
            "input_type": "categorical_metadata",
            "n_tasks": len(df),
            "spearman_failure": np.nan,
            "kendall_failure": np.nan,
            "ridge_cv_r2": r1["cv_r2"],
            "ridge_cv_rmse": r1["cv_rmse"],
            "rf_cv_r2": r2["cv_r2"],
            "logit_hard_auc": auc1,
            "rf_hard_auc": np.nan,
        })

    # Text TF-IDF baseline.
    if "task_description" in df:
        pipe_r = make_pipeline(TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1), Ridge(alpha=1.0))
        pipe_c = make_pipeline(TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=2000, class_weight="balanced"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r1 = _cv_regression_score(df["task_description"].astype(str), y, pipe_r, random_state=random_state)
            auc1 = _cv_auc_score(df["task_description"].astype(str), yb, pipe_c, random_state=random_state)
        rows.append({
            "baseline": "text_tfidf",
            "input_type": "task_description_text",
            "n_tasks": len(df),
            "spearman_failure": np.nan,
            "kendall_failure": np.nan,
            "ridge_cv_r2": r1["cv_r2"],
            "ridge_cv_rmse": r1["cv_rmse"],
            "rf_cv_r2": np.nan,
            "logit_hard_auc": auc1,
            "rf_hard_auc": np.nan,
        })
    return pd.DataFrame(rows), df


def permutation_importance_table(features_with_outcomes: pd.DataFrame, random_state: int = 20260519) -> pd.DataFrame:
    from sklearn.inspection import permutation_importance
    x, cols = feature_matrix(features_with_outcomes)
    if not cols or len(features_with_outcomes) < 10:
        return pd.DataFrame()
    y = features_with_outcomes["failure_rate"].to_numpy(dtype=float)
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=random_state, n_jobs=-1)
    model.fit(x, y)
    pi = permutation_importance(model, x, y, n_repeats=20, random_state=random_state, n_jobs=-1)
    out = pd.DataFrame({"feature": cols, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
    return out.sort_values("importance_mean", ascending=False)
