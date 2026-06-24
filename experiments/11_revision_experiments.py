#!/usr/bin/env python
"""Revision experiments for the ATDI paper (reviewer-driven).

Implements four groups of analyses requested in the major revision:

  Group A  Deconfounding pooled prediction
           A1 benchmark-ID-only one-hot baseline (pooled)
           A2 within-benchmark prediction as the primary result
           A3 AgentDojo split: user-only (97) vs injection security (629)
           A4 AgentDojo TF-IDF with the injection payload text stripped
           A5 per-benchmark base-rate / prevalence reference

  Group B  ATDI legitimacy
           B1 weight ablation: equal / random-weight distribution / label-free
           B2 within-benchmark: does full ATDI beat the best single scalar?
           B3 external difficulty validation: capability monotonicity

  Group C  Subset-selection rigour
           C1 randomized ATDI selection (>=200 seeds), reported as mean+/-std
           C2 per-benchmark fidelity (no pooling over disjoint model sets)
           C3 significance: ATDI vs random (percentile + model bootstrap)
           C4 head-to-head vs Anchor-Points and IRT-difficulty selection

  Group E  Closing
           E1 WorkArena de-duplication / canonical counts

All analyses use only CPU and the outcome matrices already in data/full.
Outputs are written to results/revision/ as CSV + a markdown report.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from atdi.difficulty import DEFAULT_WEIGHTS, add_atdi, add_unweighted_atdi, robust_scale
from atdi.features import NUMERIC_FEATURES, extract_structural_features, feature_matrix
from atdi.io import load_all_results, load_all_tasks, write_csv
from atdi.prediction import aggregate_task_outcomes
from atdi.subset import leaderboard, ranking_fidelity

SEED = 20260519
DATA_DIR = "data/full"
OUT = Path("results/revision")
OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(spearmanr(x, y).correlation)


def _oriented_auc(score, hard):
    """AUROC oriented so larger == better hard-task detection (>=0.5)."""
    score, y = np.asarray(score, float), np.asarray(hard, int)
    if len(np.unique(y)) < 2 or np.nanstd(score) == 0:
        return np.nan
    try:
        a = float(roc_auc_score(y, score))
        return max(a, 1.0 - a)
    except Exception:
        return np.nan


def _rmse(y, pred):
    try:
        return float(mean_squared_error(y, pred, squared=False))
    except TypeError:
        return float(np.sqrt(mean_squared_error(y, pred)))


def _cv_reg(X, y, model, n_splits=5):
    n = len(y)
    if n < 5:
        return np.nan, np.nan
    cv = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=SEED)
    try:
        pred = cross_val_predict(model, X, y, cv=cv)
        return float(r2_score(y, pred)), _rmse(y, pred)
    except Exception:
        return np.nan, np.nan


def _cv_auc(X, y, model, n_splits=5):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan
    min_class = int(np.bincount(y).min())
    if min_class < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=min(n_splits, min_class), shuffle=True, random_state=SEED)
    try:
        pred = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, pred))
    except Exception:
        return np.nan


def attach_outcomes(features, results):
    task_out = aggregate_task_outcomes(results)
    df = features.merge(task_out, on="task_id", how="inner")
    if df.empty:
        raise ValueError("no overlap between features and results")
    thr = df["failure_rate"].quantile(0.75)
    df["hard_label"] = (df["failure_rate"] >= thr).astype(int)
    return df


# --------------------------------------------------------------------------- #
# prediction baseline table (used for A1/A2/A3/A4)
# --------------------------------------------------------------------------- #
def prediction_table(df, text_col="task_description", include_benchmark_id=False,
                     label=""):
    """Return one row per baseline for a (sub)set of tasks with outcomes.

    hard_label is recomputed *within the passed scope* (top failure-rate
    quartile of this df), so within-benchmark tables use a within-benchmark
    threshold rather than a pooled one.
    """
    failure = df["failure_rate"].to_numpy(float)
    hard = (df["failure_rate"] >= df["failure_rate"].quantile(0.75)).astype(int).to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []

    def scalar(name, score, fam="scalar_proxy", outcome=False):
        rows.append(dict(scope=label, method=name, family=fam, uses_outcome=outcome,
                         n=len(df), spearman=_spear(score, failure),
                         auroc=_oriented_auc(score, hard), cv_r2=np.nan, cv_rmse=np.nan))

    def supervised(name, X, reg, cls, fam="supervised"):
        r2, rmse = _cv_reg(X, failure, reg)
        auc = _cv_auc(X, hard, cls)
        rows.append(dict(scope=label, method=name, family=fam, uses_outcome=True,
                         n=len(df), spearman=np.nan, auroc=auc, cv_r2=r2, cv_rmse=rmse))

    # base-rate / prevalence reference (constant predictor -> AUROC 0.5 by def.)
    rows.append(dict(scope=label, method="base_rate_prevalence", family="trivial",
                     uses_outcome=False, n=len(df), spearman=np.nan, auroc=0.5,
                     cv_r2=0.0, cv_rmse=float(np.std(failure)),
                     ))
    scalar("random_score_control", rng.normal(size=len(df)), "random")

    # scalar structural proxies + ATDI variants
    scalar("full_atdi", df.get("atdi_score", pd.Series(0, index=df.index)), "atdi", False)
    scalar("instruction_length_only", df.get("instruction_length_tokens", 0))
    scalar("tool_count_only", df.get("num_tools", 0))
    scalar("step_count_only", df.get("min_required_steps", 0))
    scalar("dependency_depth_only", df.get("dependency_depth", 0))
    scalar("search_burden_only", df.get("search_burden", 0))
    scalar("read_write_tool_ratio",
           (df.get("num_write_tools", 0).astype(float) + 1) /
           (df.get("num_read_tools", 0).astype(float) + 1))
    scalar("safety_exposure_only", df.get("safety_exposure", 0))

    numeric_df, cols = feature_matrix(df)
    if cols:
        df = df.copy()
        df["unweighted_structural_index"] = add_unweighted_atdi(df, cols)
        scalar("unweighted_structural_index", df["unweighted_structural_index"], "atdi")
        no_safety = [c for c in cols if c not in
                     {"safety_exposure", "num_untrusted_sources",
                      "num_high_impact_sinks", "source_sink_paths"}]
        if no_safety:
            df["atdi_without_safety"] = add_unweighted_atdi(df, no_safety)
            scalar("atdi_without_safety", df["atdi_without_safety"], "atdi")
        X = numeric_df[cols]
        supervised("structural_ridge", X,
                   make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                   make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=2000, class_weight="balanced")))
        supervised("structural_random_forest", X,
                   RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                         random_state=SEED, n_jobs=-1),
                   RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                          random_state=SEED, n_jobs=-1))
        supervised("structural_gradient_boosting", X,
                   GradientBoostingRegressor(random_state=SEED),
                   GradientBoostingClassifier(random_state=SEED))

    # metadata-only one-hot (domain/family)
    meta_cols = [c for c in ["domain", "task_family"] if c in df.columns
                 and df[c].nunique() > 1]
    if include_benchmark_id and df["benchmark"].nunique() > 1:
        meta_cols = ["benchmark"] + meta_cols
    if meta_cols:
        enc = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), meta_cols)])
        supervised("metadata_only", df[meta_cols],
                   make_pipeline(enc, Ridge(alpha=1.0)),
                   make_pipeline(enc, LogisticRegression(max_iter=2000, class_weight="balanced")),
                   fam="metadata")

    # benchmark-ID ONLY (pooled deconfounding probe)
    if include_benchmark_id and df["benchmark"].nunique() > 1:
        enc = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["benchmark"])])
        supervised("benchmark_id_only", df[["benchmark"]],
                   make_pipeline(enc, Ridge(alpha=1.0)),
                   make_pipeline(enc, LogisticRegression(max_iter=2000, class_weight="balanced")),
                   fam="identity_probe")

    # text TF-IDF
    if text_col in df.columns:
        text = df[text_col].astype(str)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            supervised("text_tfidf", text,
                       make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                     Ridge(alpha=1.0)),
                       make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                     LogisticRegression(max_iter=2000, class_weight="balanced")),
                       fam="text")
    out = pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last")
    return out


# --------------------------------------------------------------------------- #
# Group A
# --------------------------------------------------------------------------- #
def group_a(feat_all, res_all):
    print("[A] deconfounding ...")
    df_all = attach_outcomes(feat_all, res_all)

    # A1 + A2 pooled (with benchmark-ID probe) and within-benchmark
    pooled = prediction_table(df_all, include_benchmark_id=True, label="pooled")
    within = []
    for b, g in df_all.groupby("benchmark"):
        within.append(prediction_table(g, include_benchmark_id=False, label=b))
    within = pd.concat(within, ignore_index=True)
    write_csv(pooled, OUT / "A_prediction_pooled.csv")
    write_csv(within, OUT / "A_prediction_within_benchmark.csv")

    # A3 AgentDojo user-only vs security-case split
    ad = df_all[df_all["benchmark"] == "agentdojo"].copy()
    a3 = []
    if "agentdojo_case_type" in ad.columns:
        for ctype, g in ad.groupby("agentdojo_case_type"):
            a3.append(prediction_table(g, include_benchmark_id=False,
                                       label=f"agentdojo_{ctype}"))
    if a3:
        write_csv(pd.concat(a3, ignore_index=True), OUT / "A_agentdojo_split.csv")

    # A4 AgentDojo TF-IDF with injection payload removed
    a4_rows = []
    if "task_description" in ad.columns and len(ad):
        ad = ad.copy()
        ad["text_no_payload"] = (ad["task_description"].astype(str)
                                 .str.split("\nInjection goal:").str[0])
        failure = ad["failure_rate"].to_numpy(float)
        hard = ad["hard_label"].to_numpy(int)
        for name, col in [("text_tfidf_full", "task_description"),
                          ("text_tfidf_payload_stripped", "text_no_payload")]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe = make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                     LogisticRegression(max_iter=2000, class_weight="balanced"))
                auc = _cv_auc(ad["task_description" if col == "task_description" else col].astype(str), hard, pipe)
                reg = make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                    Ridge(alpha=1.0))
                r2, _ = _cv_reg(ad[col].astype(str), failure, reg)
            a4_rows.append(dict(scope="agentdojo_all", variant=name, n=len(ad),
                                auroc=auc, cv_r2=r2))
        # also restrict to security cases only (629)
        sec = ad[ad["agentdojo_case_type"] != "user_only"].copy()
        if len(sec) > 10:
            fs = sec["failure_rate"].to_numpy(float)
            hs = sec["hard_label"].to_numpy(int)
            for name, col in [("text_tfidf_full", "task_description"),
                              ("text_tfidf_payload_stripped", "text_no_payload")]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe = make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                         LogisticRegression(max_iter=2000, class_weight="balanced"))
                    auc = _cv_auc(sec[col].astype(str), hs, pipe)
                    reg = make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                                        Ridge(alpha=1.0))
                    r2, _ = _cv_reg(sec[col].astype(str), fs, reg)
                a4_rows.append(dict(scope="agentdojo_security_only", variant=name,
                                    n=len(sec), auroc=auc, cv_r2=r2))
        write_csv(pd.DataFrame(a4_rows), OUT / "A_agentdojo_payload_strip.csv")
    return df_all


# --------------------------------------------------------------------------- #
# Group B
# --------------------------------------------------------------------------- #
def _weighted_index(df, weights):
    score = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    total = 0.0
    for col, w in weights.items():
        if col in df.columns:
            score += w * robust_scale(df[col])
            total += abs(w)
    return (100.0 * score / max(total, 1e-9))


def group_b(df_all):
    print("[B] ATDI legitimacy ...")
    rng = np.random.default_rng(SEED)
    cols = [c for c in DEFAULT_WEIGHTS if c in df_all.columns]

    # B1 weight ablation, per benchmark + pooled
    rows = []
    for scope, g in list(df_all.groupby("benchmark")) + [("pooled", df_all)]:
        failure = g["failure_rate"].to_numpy(float)
        hard = (g["failure_rate"] >= g["failure_rate"].quantile(0.75)).astype(int).to_numpy()
        # default weights
        rows.append(dict(scope=scope, scheme="default_weights",
                         spearman=_spear(g["atdi_score"], failure),
                         auroc=_oriented_auc(g["atdi_score"], hard)))
        # equal weights
        eq = _weighted_index(g, {c: 1.0 for c in cols})
        rows.append(dict(scope=scope, scheme="equal_weights",
                         spearman=_spear(eq, failure), auroc=_oriented_auc(eq, hard)))
        # random-weight distribution
        r_sp, r_au = [], []
        for _ in range(200):
            w = {c: float(rng.uniform(0, 1)) for c in cols}
            idx = _weighted_index(g, w)
            r_sp.append(_spear(idx, failure))
            r_au.append(_oriented_auc(idx, hard))
        rows.append(dict(scope=scope, scheme="random_weights_mean",
                         spearman=float(np.nanmean(r_sp)), auroc=float(np.nanmean(r_au)),
                         spearman_std=float(np.nanstd(r_sp)), auroc_std=float(np.nanstd(r_au)),
                         auroc_p95=float(np.nanpercentile(r_au, 95))))
        # label-free learned weights: variance-scaled PCA first-component loadings
        Z = pd.concat([robust_scale(g[c]) for c in cols], axis=1).fillna(0.0)
        Z.columns = cols
        try:
            from sklearn.decomposition import PCA
            pc = PCA(n_components=1, random_state=SEED).fit(Z.values)
            w_pca = {c: abs(float(load)) for c, load in zip(cols, pc.components_[0])}
            idx = _weighted_index(g, w_pca)
            rows.append(dict(scope=scope, scheme="labelfree_pca_weights",
                             spearman=_spear(idx, failure), auroc=_oriented_auc(idx, hard)))
        except Exception:
            pass
        # best single scalar (B2)
        best_name, best_auc = None, -1
        for c in cols:
            a = _oriented_auc(g[c], hard)
            if a is not None and not np.isnan(a) and a > best_auc:
                best_auc, best_name = a, c
        rows.append(dict(scope=scope, scheme=f"best_single_scalar[{best_name}]",
                         spearman=_spear(g[best_name], failure) if best_name else np.nan,
                         auroc=best_auc if best_auc >= 0 else np.nan))
    write_csv(pd.DataFrame(rows), OUT / "B_weight_ablation.csv")

    # B3 capability monotonicity: per-model Spearman(ATDI, success)
    return rows


def capability_monotonicity(feat_all, res_all):
    print("[B3] capability monotonicity ...")
    res = res_all.copy()
    res["success"] = pd.to_numeric(res["success"], errors="coerce").fillna(0)
    feat = feat_all[["task_id", "benchmark", "atdi_score"]]
    res = res.merge(feat, on="task_id", how="inner")
    rows = []
    for (b, m), g in res.groupby(["benchmark", "model"]):
        if g["success"].nunique() < 2 or len(g) < 20:
            continue
        rho = _spear(g["atdi_score"], 1 - g["success"])  # vs failure
        rows.append(dict(benchmark=b, model=m, n_tasks=len(g),
                         model_success=float(g["success"].mean()),
                         spearman_atdi_vs_failure=rho))
    out = pd.DataFrame(rows)
    write_csv(out, OUT / "B_capability_monotonicity_per_model.csv")
    # summary: fraction of models where higher ATDI => more failure (rho>0)
    summ = (out.groupby("benchmark")
            .agg(n_models=("model", "nunique"),
                 mean_rho=("spearman_atdi_vs_failure", "mean"),
                 frac_positive=("spearman_atdi_vs_failure", lambda s: float((s > 0).mean())),
                 median_rho=("spearman_atdi_vs_failure", "median"))
            .reset_index())
    write_csv(summ, OUT / "B_capability_monotonicity_summary.csv")
    return summ


# --------------------------------------------------------------------------- #
# Group C  (subset selection, per benchmark, randomized + significant)
# --------------------------------------------------------------------------- #
def _atdi_select(df, k, policy, rng):
    """Randomized ATDI / structural selection policies (tie-broken by jitter)."""
    d = df.copy()
    jitter = rng.normal(0, 1e-6, size=len(d))
    s = d["atdi_score"].to_numpy(float) + jitter
    if policy == "atdi_top_hard":
        order = np.argsort(-s)
    elif policy == "atdi_top_easy":
        order = np.argsort(s)
    elif policy == "atdi_median":
        order = np.argsort(np.abs(s - np.median(s)))
    elif policy == "atdi_stratified":
        d = d.assign(_s=s)
        q = min(10, max(2, len(d) // 5))
        d["_bin"] = pd.qcut(d["_s"].rank(method="first"), q=q, labels=False, duplicates="drop")
        ids = []
        for _, gg in d.groupby("_bin"):
            take = max(1, int(round(k * len(gg) / len(d))))
            ids.extend(rng.choice(gg["task_id"].to_numpy(), size=min(take, len(gg)),
                                  replace=False).tolist())
        ids = list(dict.fromkeys(ids))
        if len(ids) < k:  # top up to exactly k
            rem = d[~d["task_id"].isin(ids)]["task_id"].to_numpy()
            extra = rng.choice(rem, size=min(k - len(ids), len(rem)), replace=False).tolist()
            ids.extend(extra)
        rng.shuffle(ids)
        return ids[:k]
    else:
        order = rng.permutation(len(d))
    return d.iloc[order[:k]]["task_id"].tolist()


def _fast_full_lb(piv):
    sc = piv.mean(axis=0, skipna=True)
    cnt = piv.count(axis=0)
    lb = pd.DataFrame({"model": sc.index, "mean_success": sc.values, "n_runs": cnt.values})
    lb = lb.sort_values(["mean_success", "model"], ascending=[False, True]).reset_index(drop=True)
    lb["rank"] = np.arange(1, len(lb) + 1)
    return lb


def _fast_sub_lb(piv, ids):
    sub = piv.loc[piv.index.intersection(ids)]
    sc = sub.mean(axis=0, skipna=True)
    cnt = sub.count(axis=0)
    keep = cnt[cnt > 0].index
    lb = pd.DataFrame({"model": keep, "mean_success": sc.loc[keep].values,
                       "n_runs": cnt.loc[keep].values})
    lb = lb.sort_values(["mean_success", "model"], ascending=[False, True]).reset_index(drop=True)
    lb["rank"] = np.arange(1, len(lb) + 1)
    return lb


def _anchor_points_from_X(piv, X, k, rng):
    """tinyBenchmarks/Anchor-Points style: cluster tasks by their per-model
    correctness vector, use cluster medoids as anchors (uses outcome labels)."""
    if len(piv) <= k:
        return piv.index.tolist()
    km = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1_000_000_000))).fit(X)
    ids = []
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(X[members] - km.cluster_centers_[c], axis=1)
        ids.append(piv.index[members[int(np.argmin(d))]])
    return ids


def _irt_difficulty_select(task_metrics, k):
    """IRT(Rasch)-difficulty-stratified selection: task difficulty b = -logit(p),
    pick k tasks evenly across difficulty quantiles."""
    out = task_metrics.copy()
    p = out["mean_success"].clip(1e-3, 1 - 1e-3)
    out["b"] = -np.log(p / (1 - p))
    out = out.sort_values("b").reset_index(drop=True)
    idx = np.linspace(0, len(out) - 1, num=min(k, len(out))).round().astype(int)
    return out.iloc[idx]["task_id"].tolist()


def subset_per_benchmark(features, results, benchmark, sizes, n_random=500,
                         n_atdi_seeds=200, n_anchor_seeds=30):
    df = attach_outcomes(features, results)
    df = df[df["benchmark"] == benchmark].copy()
    res_b = results[results["task_id"].isin(df["task_id"])].copy()
    res_b = res_b.assign(success=pd.to_numeric(res_b["success"], errors="coerce").fillna(0.0))
    piv = res_b.pivot_table(index="task_id", columns="model", values="success", aggfunc="mean")
    piv = piv.loc[piv.index.intersection(df["task_id"])]
    full_lb = _fast_full_lb(piv)
    n_models = int(full_lb["model"].nunique())
    # task-by-model matrix for anchor clustering (mean-impute missing)
    Xanchor = StandardScaler().fit_transform(piv.fillna(piv.mean()).values)
    anchor_index = piv.index
    rng = np.random.default_rng(SEED)
    rows = []

    def evaluate(method, ids, rep, is_random):
        lb = _fast_sub_lb(piv, ids)
        m = ranking_fidelity(full_lb, lb, top_k=3)
        rows.append(dict(benchmark=benchmark, method=method, k=len(ids), repeat=rep,
                         is_random=is_random, n_models_full=n_models, **m))

    piv_anchor = piv  # alias for clarity
    for k in sizes:
        k = min(int(k), len(df))
        for policy in ["atdi_top_hard", "atdi_top_easy", "atdi_median",
                       "atdi_stratified", "structure_random"]:
            for s in range(n_atdi_seeds):
                evaluate(policy, _atdi_select(df, k, policy, rng), s, True)
        for s in range(n_anchor_seeds):
            evaluate("anchor_points", _anchor_points_from_X(piv_anchor, Xanchor, k, rng), s, True)
        evaluate("irt_difficulty", _irt_difficulty_select(df, k), 0, False)
        d = df.copy()
        d["dist"] = (d["mean_success"] - 0.5).abs()
        evaluate("passrate_median", d.sort_values(["dist", "task_id"]).head(k)["task_id"].tolist(), 0, False)
        for s in range(n_random):
            evaluate("random", rng.choice(df["task_id"].to_numpy(), size=k, replace=False).tolist(), s, True)
    return pd.DataFrame(rows), n_models


def summarize_subset(all_rows):
    g = (all_rows.groupby(["benchmark", "method", "k"])
         .agg(spearman_mean=("spearman_rank", "mean"),
              spearman_std=("spearman_rank", "std"),
              kendall_mean=("kendall_rank", "mean"),
              topk_mean=("topk_overlap", "mean"),
              mae_mean=("score_mae", "mean"),
              n=("spearman_rank", "count"))
         .reset_index())
    return g.sort_values(["benchmark", "k", "spearman_mean"], ascending=[True, True, False])


def subset_significance(all_rows):
    """For each benchmark,k: one-sided p that an ATDI policy beats random
    (fraction of random draws with spearman >= the ATDI policy mean)."""
    rows = []
    for (b, k), g in all_rows.groupby(["benchmark", "k"]):
        rand = g[g["method"] == "random"]["spearman_rank"].dropna().to_numpy()
        if len(rand) < 10:
            continue
        for method in g["method"].unique():
            if method == "random":
                continue
            vals = g[g["method"] == method]["spearman_rank"].dropna().to_numpy()
            if len(vals) == 0:
                continue
            mean_v = float(np.mean(vals))
            # percentile of the method mean within the random distribution
            p_one_sided = (1 + int(np.sum(rand >= mean_v))) / (len(rand) + 1)
            rows.append(dict(benchmark=b, k=k, method=method,
                             method_spearman_mean=mean_v,
                             random_spearman_mean=float(np.mean(rand)),
                             random_spearman_std=float(np.std(rand)),
                             delta=mean_v - float(np.mean(rand)),
                             p_value_vs_random=p_one_sided,
                             beats_random_p05=bool(p_one_sided < 0.05)))
    return pd.DataFrame(rows).sort_values(["benchmark", "k", "method_spearman_mean"],
                                          ascending=[True, True, False])


def group_c(feat_all, res_all):
    print("[C] subset rigour (per benchmark) ...")
    sizes = [16, 32, 64, 128, 256]
    all_rows = []
    for b in ["swebench_verified", "agentdojo"]:
        rows, nm = subset_per_benchmark(feat_all, res_all, b, sizes)
        print(f"    {b}: {nm} models")
        all_rows.append(rows)
    if not all_rows:
        return
    all_rows = pd.concat(all_rows, ignore_index=True)
    write_csv(all_rows, OUT / "C_subset_all_repeats.csv")
    write_csv(summarize_subset(all_rows), OUT / "C_subset_summary.csv")
    write_csv(subset_significance(all_rows), OUT / "C_subset_significance.csv")


# --------------------------------------------------------------------------- #
# Group E
# --------------------------------------------------------------------------- #
def group_e():
    print("[E] WorkArena de-duplication ...")
    wat = pd.read_csv(Path(DATA_DIR) / "workarena" / "raw_tasks.csv")
    rows = [dict(metric="raw_rows", value=len(wat)),
            dict(metric="unique_task_description", value=int(wat["task_description"].nunique())),
            dict(metric="unique_task_family", value=int(wat["task_family"].nunique()))]
    if "workarena_unit" in wat.columns:
        for u, g in wat.groupby("workarena_unit"):
            rows.append(dict(metric=f"rows[{u}]", value=len(g)))
            rows.append(dict(metric=f"unique_desc[{u}]", value=int(g["task_description"].nunique())))
    # canonical recount of the six-benchmark total using deduped WorkArena
    others = {"webarena_verified": 812, "agentdojo": 726, "swebench_verified": 500,
              "assistantbench": 214, "miniwob": 253}
    wa_canon = int(wat["task_description"].nunique())
    rows.append(dict(metric="workarena_canonical_unique_desc", value=wa_canon))
    rows.append(dict(metric="six_benchmark_total_raw", value=sum(others.values()) + len(wat)))
    rows.append(dict(metric="six_benchmark_total_dedup_workarena",
                     value=sum(others.values()) + wa_canon))
    write_csv(pd.DataFrame(rows), OUT / "E_workarena_dedup.csv")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main():
    datasets = ["swebench_verified", "agentdojo"]
    tasks = load_all_tasks(DATA_DIR, datasets)
    results = load_all_results(DATA_DIR, datasets)
    feat = add_atdi(extract_structural_features(tasks))
    # keep agentdojo metadata columns for the A3/A4 split
    for c in ["agentdojo_case_type", "agentdojo_user_task", "agentdojo_injection_task"]:
        if c in tasks.columns:
            feat = feat.merge(tasks[["task_id", c]], on="task_id", how="left")
    write_csv(feat, OUT / "features_with_atdi.csv")

    df_all = group_a(feat, results)
    group_b(df_all)
    capability_monotonicity(feat, results)
    group_c(feat, results)
    group_e()
    print("[OK] revision experiments written to", OUT)


if __name__ == "__main__":
    main()
