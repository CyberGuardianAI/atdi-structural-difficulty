#!/usr/bin/env python
"""Group D: does static task structure predict agent difficulty on WEB benchmarks?

Uses the AgentRewardBench-derived multi-model per-task outcome matrix
(data/full/web_arb/) built by experiments/12_fetch_web_outcomes.py.

Web benchmarks here have only 3-4 models, so leaderboard subset selection is
not meaningful; we therefore run the two analyses that ARE well powered:
  D1 prediction baselines (per benchmark + pooled web) -- structural / text /
     ATDI / scalar / random vs per-task failure rate
  D2 capability monotonicity -- per-model Spearman(ATDI, failure)

Outputs to results/revision/ (D_*.csv).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atdi.difficulty import add_atdi, add_unweighted_atdi
from atdi.features import extract_structural_features, feature_matrix
from atdi.io import write_csv
from atdi.prediction import aggregate_task_outcomes

SEED = 20260519
WEB = Path("data/full/web_arb")
OUT = Path("results/revision")


def _spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(spearmanr(x, y).correlation)


def _auc(score, hard):
    score, y = np.asarray(score, float), np.asarray(hard, int)
    if len(np.unique(y)) < 2 or np.nanstd(score) == 0:
        return np.nan
    try:
        a = float(roc_auc_score(y, score))
        return max(a, 1 - a)
    except Exception:
        return np.nan


def _cv_reg(X, y, model):
    if len(y) < 5:
        return np.nan
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    try:
        pred = cross_val_predict(model, X, y, cv=cv)
        return float(r2_score(y, pred))
    except Exception:
        return np.nan


def _cv_auc(X, y, model):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan
    mc = int(np.bincount(y).min())
    if mc < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=min(5, mc), shuffle=True, random_state=SEED)
    try:
        pred = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, pred))
    except Exception:
        return np.nan


def predict_table(df, label):
    failure = df["failure_rate"].to_numpy(float)
    thr = df["failure_rate"].quantile(0.75)
    hard = (df["failure_rate"] >= thr).astype(int).to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []

    def scalar(name, score, fam="scalar"):
        rows.append(dict(scope=label, method=name, family=fam, n=len(df),
                         spearman=_spear(score, failure), auroc=_auc(score, hard), cv_r2=np.nan))

    def sup(name, X, reg, cls, fam="supervised"):
        rows.append(dict(scope=label, method=name, family=fam, n=len(df), spearman=np.nan,
                         auroc=_cv_auc(X, hard, cls), cv_r2=_cv_reg(X, failure, reg)))

    scalar("random_score_control", rng.normal(size=len(df)), "random")
    scalar("full_atdi", df["atdi_score"], "atdi")
    scalar("instruction_length_only", df.get("instruction_length_tokens", 0))
    scalar("step_count_only", df.get("min_required_steps", 0))
    scalar("search_burden_only", df.get("search_burden", 0))
    scalar("safety_exposure_only", df.get("safety_exposure", 0))
    numeric_df, cols = feature_matrix(df)
    if cols:
        d2 = df.copy()
        d2["unweighted_structural_index"] = add_unweighted_atdi(d2, cols)
        scalar("unweighted_structural_index", d2["unweighted_structural_index"], "atdi")
        X = numeric_df[cols]
        sup("structural_ridge", X, make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")))
        sup("structural_random_forest", X,
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1))
    if "task_description" in df.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sup("text_tfidf", df["task_description"].astype(str),
                make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1), Ridge(alpha=1.0)),
                make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                              LogisticRegression(max_iter=2000, class_weight="balanced")), "text")
    return pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last")


def main():
    tasks = pd.read_csv(WEB / "web_raw_tasks.csv")
    results = pd.read_csv(WEB / "web_raw_results.csv")
    feat = add_atdi(extract_structural_features(tasks))
    feat = feat.merge(tasks[["task_id", "benchmark"]].rename(columns={"benchmark": "bench2"}),
                      on="task_id", how="left")
    feat["benchmark"] = feat["bench2"].fillna(feat["benchmark"])
    feat = feat.drop(columns=["bench2"])
    write_csv(feat, OUT / "D_web_features_with_atdi.csv")

    task_out = aggregate_task_outcomes(results)
    df = feat.merge(task_out, on="task_id", how="inner")
    print("web tasks with outcomes:", len(df))
    print(df.groupby("benchmark").agg(n=("task_id", "size"),
                                      mean_atdi=("atdi_score", "mean"),
                                      mean_failure=("failure_rate", "mean")).round(2).to_string())

    # D1 prediction: per benchmark + pooled web
    tabs = [predict_table(df, "web_pooled")]
    for b, g in df.groupby("benchmark"):
        if len(g) >= 20:
            tabs.append(predict_table(g, b))
    write_csv(pd.concat(tabs, ignore_index=True), OUT / "D_web_prediction.csv")

    # D2 capability monotonicity (per model)
    res = results.merge(feat[["task_id", "benchmark", "atdi_score"]], on="task_id", how="inner")
    res["success"] = pd.to_numeric(res["success"], errors="coerce").fillna(0)
    rows = []
    for (b, m), g in res.groupby(["benchmark", "model"]):
        if g["success"].nunique() < 2 or len(g) < 15:
            continue
        rows.append(dict(benchmark=b, model=m, n_tasks=len(g),
                         model_success=float(g["success"].mean()),
                         spearman_atdi_vs_failure=_spear(g["atdi_score"], 1 - g["success"])))
    mono = pd.DataFrame(rows)
    write_csv(mono, OUT / "D_web_capability_monotonicity.csv")
    if len(mono):
        summ = (mono.groupby("benchmark")
                .agg(n_models=("model", "nunique"),
                     mean_rho=("spearman_atdi_vs_failure", "mean"),
                     frac_positive=("spearman_atdi_vs_failure", lambda s: float((s > 0).mean())))
                .reset_index())
        write_csv(summ, OUT / "D_web_capability_monotonicity_summary.csv")
        print(summ.round(3).to_string(index=False))
    print("[OK] wrote D_web_* to", OUT)


if __name__ == "__main__":
    main()
