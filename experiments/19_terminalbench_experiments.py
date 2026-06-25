#!/usr/bin/env python
"""Full ATDI experiment suite on Terminal-Bench 2.0 (third DENSE axis).

Mirrors the methodology of experiments 11/16/17 so numbers are directly
comparable to SWE-bench and AgentDojo. Produces, for the terminal/CLI axis:
  TB_prediction.csv            within-benchmark prediction (incl. structural ceiling)
  TB_incremental_value.csv     text / structure / text+structure / residualization
  TB_weight_ablation.csv       default / equal / random / PCA / best-scalar
  TB_capability_monotonicity*  per-agent Spearman(ATDI, failure)
  TB_subset_summary.csv        per-benchmark subset rank fidelity (dense, M=73)
  TB_subset_significance.csv   ATDI/compression vs random, one-sided p
  TB_bootstrap_ci.csv          bootstrap 95% CI for headline AUROCs
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atdi.difficulty import DEFAULT_WEIGHTS, add_atdi, add_unweighted_atdi, robust_scale
from atdi.features import extract_structural_features, feature_matrix
from atdi.prediction import aggregate_task_outcomes
from atdi.subset import leaderboard, ranking_fidelity

SEED = 20260519
OUT = Path("results/revision")
DATA = Path("data/full/terminalbench")
TFIDF = dict(max_features=8000, ngram_range=(1, 2), min_df=1)
rng_g = np.random.default_rng(SEED)


def _tfidf():
    return TfidfVectorizer(**TFIDF)


def cv_auc(X, y, model):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan
    mc = int(np.bincount(y).min())
    if mc < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=min(5, mc), shuffle=True, random_state=SEED)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))
    except Exception:
        return np.nan


def cv_r2(X, y, model):
    if len(y) < 5:
        return np.nan
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = cross_val_predict(model, X, y, cv=cv)
        return float(r2_score(y, p))
    except Exception:
        return np.nan


def oauc(score, hard):
    score, y = np.asarray(score, float), np.asarray(hard, int)
    if len(np.unique(y)) < 2 or np.nanstd(score) == 0:
        return np.nan
    a = roc_auc_score(y, score)
    return float(max(a, 1 - a))


def boot_ci(score, hard, n=2000):
    score, hard = np.asarray(score, float), np.asarray(hard, int)
    if len(np.unique(hard)) < 2 or np.nanstd(score) == 0:
        return (np.nan, np.nan, np.nan)
    if roc_auc_score(hard, score) < 0.5:
        score = -score
    pt = roc_auc_score(hard, score)
    rng = np.random.default_rng(SEED)
    bs = []
    idx = np.arange(len(score))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(hard[b])) < 2:
            continue
        bs.append(roc_auc_score(hard[b], score[b]))
    return (float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def load():
    tasks = pd.read_csv(DATA / "raw_tasks.csv")
    results = pd.read_csv(DATA / "raw_results.csv")
    feat = add_atdi(extract_structural_features(tasks))
    df = feat.merge(aggregate_task_outcomes(results), on="task_id", how="inner")
    return feat, results, df


# --------------------------------------------------------------------------- #
def prediction(df):
    failure = df["failure_rate"].to_numpy(float)
    hard = (failure >= np.quantile(failure, 0.75)).astype(int)
    text = df["task_description"].astype(str)
    Xn, cols = feature_matrix(df); Xn = Xn[cols]
    rows = []

    def scalar(name, s):
        rows.append(dict(method=name, auroc=oauc(s, hard), cv_r2=np.nan,
                         spearman=float(spearmanr(np.asarray(s, float), failure).correlation)))

    def sup(name, X, reg, cls):
        rows.append(dict(method=name, auroc=cv_auc(X, hard, cls), cv_r2=cv_r2(X, failure, reg),
                         spearman=np.nan))

    scalar("random_score_control", rng_g.normal(size=len(df)))
    scalar("full_atdi", df["atdi_score"])
    for c in ["instruction_length_tokens", "min_required_steps", "dependency_depth",
              "search_burden", "safety_exposure", "num_tools"]:
        if c in df:
            scalar(f"{c}_only", df[c])
    df = df.copy(); df["unweighted"] = add_unweighted_atdi(df, cols)
    scalar("unweighted_structural_index", df["unweighted"])
    sup("structural_ridge", Xn, make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")))
    sup("structural_random_forest", Xn,
        RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1))
    sup("structural_gradient_boosting", Xn,
        GradientBoostingRegressor(random_state=SEED), GradientBoostingClassifier(random_state=SEED))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sup("text_tfidf", text, make_pipeline(_tfidf(), Ridge(alpha=1.0)),
            make_pipeline(_tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced")))
    return pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last")


def incremental(df):
    failure = df["failure_rate"].to_numpy(float)
    hard = (failure >= np.quantile(failure, 0.75)).astype(int)
    text = df["task_description"].astype(str)
    Xn, cols = feature_matrix(df); Xn = Xn[cols]
    rf_c = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    rf_r = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    txt_c = make_pipeline(_tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    txt_r = make_pipeline(_tfidf(), Ridge(alpha=1.0))
    auc_text, auc_struct = cv_auc(text, hard, txt_c), cv_auc(Xn, hard, rf_c)
    r2_text, r2_struct = cv_r2(text, failure, txt_r), cv_r2(Xn, failure, rf_r)
    both = df[["task_description"] + cols].copy(); both["task_description"] = both["task_description"].astype(str)
    pre = ColumnTransformer([("txt", _tfidf(), "task_description"), ("num", StandardScaler(), cols)])
    auc_both = cv_auc(both, hard, make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced")))
    r2_both = cv_r2(both, failure, make_pipeline(pre, Ridge(alpha=1.0)))
    cv = KFold(5, shuffle=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resid = failure - cross_val_predict(txt_r, text, failure, cv=cv)
    r2_resid = cv_r2(Xn, resid, rf_r)
    return pd.DataFrame([dict(scope="terminalbench", n=len(df), auc_text=auc_text, auc_struct=auc_struct,
                             auc_both=auc_both, d_auc=auc_both - auc_text, r2_text=r2_text,
                             r2_struct=r2_struct, r2_both=r2_both, r2_resid=r2_resid)])


def ablation(df):
    failure = df["failure_rate"].to_numpy(float)
    hard = (failure >= np.quantile(failure, 0.75)).astype(int)
    cols = [c for c in DEFAULT_WEIGHTS if c in df.columns]

    def widx(w):
        sc = pd.Series(0.0, index=df.index); tot = 0.0
        for c, wv in w.items():
            if c in df:
                sc += wv * robust_scale(df[c]); tot += abs(wv)
        return 100 * sc / max(tot, 1e-9)
    rows = [dict(scheme="default", auroc=oauc(df["atdi_score"], hard)),
            dict(scheme="equal", auroc=oauc(widx({c: 1.0 for c in cols}), hard))]
    aus = []
    for _ in range(200):
        aus.append(oauc(widx({c: float(rng_g.uniform(0, 1)) for c in cols}), hard))
    rows.append(dict(scheme="random_mean", auroc=float(np.nanmean(aus))))
    from sklearn.decomposition import PCA
    Z = pd.concat([robust_scale(df[c]) for c in cols], axis=1).fillna(0.0); Z.columns = cols
    pc = PCA(1, random_state=SEED).fit(Z.values)
    rows.append(dict(scheme="labelfree_pca", auroc=oauc(widx({c: abs(float(l)) for c, l in zip(cols, pc.components_[0])}), hard)))
    best = max(((c, oauc(df[c], hard)) for c in cols if oauc(df[c], hard) == oauc(df[c], hard)), key=lambda x: x[1])
    rows.append(dict(scheme=f"best_scalar[{best[0]}]", auroc=best[1]))
    return pd.DataFrame(rows)


def monotonicity(feat, results):
    res = results.merge(feat[["task_id", "atdi_score"]], on="task_id", how="inner")
    res["success"] = pd.to_numeric(res["success"], errors="coerce").fillna(0)
    rows = []
    for m, g in res.groupby("model"):
        if g["success"].nunique() < 2 or len(g) < 15:
            continue
        rows.append(dict(model=m, n_tasks=len(g), model_success=float(g["success"].mean()),
                         rho=float(spearmanr(g["atdi_score"], 1 - g["success"]).correlation)))
    out = pd.DataFrame(rows)
    summ = pd.DataFrame([dict(benchmark="terminalbench", n_models=out["model"].nunique(),
                              mean_rho=float(out["rho"].mean()),
                              frac_positive=float((out["rho"] > 0).mean()))])
    return out, summ


# ---- subset (dense, M=73) ----
def _fast_lb(piv, ids=None):
    sub = piv if ids is None else piv.loc[piv.index.intersection(ids)]
    sc = sub.mean(0, skipna=True); cnt = sub.count(0); keep = cnt[cnt > 0].index
    lb = pd.DataFrame({"model": keep, "mean_success": sc.loc[keep].values, "n_runs": cnt.loc[keep].values})
    lb = lb.sort_values(["mean_success", "model"], ascending=[False, True]).reset_index(drop=True)
    lb["rank"] = np.arange(1, len(lb) + 1)
    return lb


def _atdi_select(df, k, policy, rng):
    s = df["atdi_score"].to_numpy(float) + rng.normal(0, 1e-6, len(df))
    if policy == "atdi_top_hard": order = np.argsort(-s)
    elif policy == "atdi_top_easy": order = np.argsort(s)
    elif policy == "atdi_median": order = np.argsort(np.abs(s - np.median(s)))
    elif policy == "atdi_stratified":
        d = df.assign(_s=s); q = min(10, max(2, len(d) // 5))
        d["_b"] = pd.qcut(d["_s"].rank(method="first"), q=q, labels=False, duplicates="drop")
        ids = []
        for _, gg in d.groupby("_b"):
            ids.extend(rng.choice(gg["task_id"].to_numpy(), min(max(1, round(k * len(gg) / len(d))), len(gg)), replace=False).tolist())
        ids = list(dict.fromkeys(ids))
        if len(ids) < k:
            rem = d[~d.task_id.isin(ids)].task_id.to_numpy()
            ids += rng.choice(rem, min(k - len(ids), len(rem)), replace=False).tolist()
        rng.shuffle(ids); return ids[:k]
    else: order = rng.permutation(len(df))
    return df.iloc[order[:k]]["task_id"].tolist()


def _anchor(piv, X, k, rng):
    if len(piv) <= k: return piv.index.tolist()
    km = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1e9))).fit(X)
    ids = []
    for c in range(k):
        mem = np.where(km.labels_ == c)[0]
        if len(mem):
            ids.append(piv.index[mem[int(np.argmin(np.linalg.norm(X[mem] - km.cluster_centers_[c], axis=1)))]])
    return ids


def _irt(tm, k):
    p = tm["mean_success"].clip(1e-3, 1 - 1e-3); b = -np.log(p / (1 - p))
    o = tm.assign(b=b).sort_values("b").reset_index(drop=True)
    return o.iloc[np.linspace(0, len(o) - 1, min(k, len(o))).round().astype(int)]["task_id"].tolist()


def subset(feat, results, df, sizes=(16, 32, 64), n_rand=500, n_atdi=200, n_anchor=30):
    res = results.assign(success=pd.to_numeric(results["success"], errors="coerce").fillna(0))
    piv = res.pivot_table(index="task_id", columns="model", values="success", aggfunc="mean")
    piv = piv.loc[piv.index.intersection(df["task_id"])]
    full = _fast_lb(piv); nm = full["model"].nunique()
    Xa = StandardScaler().fit_transform(piv.fillna(piv.mean()).values)
    rng = np.random.default_rng(SEED); rows = []

    def ev(method, ids, rep):
        rows.append(dict(method=method, k=len(ids), repeat=rep, **ranking_fidelity(full, _fast_lb(piv, ids), top_k=3)))
    for k in sizes:
        k = min(k, len(df))
        for pol in ["atdi_top_hard", "atdi_top_easy", "atdi_median", "atdi_stratified", "structure_random"]:
            for s in range(n_atdi): ev(pol, _atdi_select(df, k, pol, rng), s)
        for s in range(n_anchor): ev("anchor_points", _anchor(piv, Xa, k, rng), s)
        ev("irt_difficulty", _irt(df, k), 0)
        for s in range(n_rand): ev("random", rng.choice(df.task_id.to_numpy(), k, replace=False).tolist(), s)
    allr = pd.DataFrame(rows)
    summ = (allr.groupby(["method", "k"]).agg(spearman_mean=("spearman_rank", "mean"),
            spearman_std=("spearman_rank", "std"), mae_mean=("score_mae", "mean"),
            n=("spearman_rank", "count")).reset_index().sort_values(["k", "spearman_mean"], ascending=[True, False]))
    sig = []
    for k, g in allr.groupby("k"):
        rand = g[g.method == "random"]["spearman_rank"].dropna().to_numpy()
        for m in g.method.unique():
            if m == "random": continue
            v = g[g.method == m]["spearman_rank"].dropna().to_numpy()
            if not len(v): continue
            mv = float(np.mean(v))
            p = (1 + int(np.sum(rand >= mv))) / (len(rand) + 1)
            sig.append(dict(k=k, method=m, method_spearman=mv, random_spearman=float(np.mean(rand)),
                            delta=mv - float(np.mean(rand)), p_value=p, beats_p05=bool(p < 0.05)))
    return summ, pd.DataFrame(sig).sort_values(["k", "method_spearman"], ascending=[True, False]), nm


def bootstrap(feat, results, df):
    failure = df["failure_rate"].to_numpy(float)
    hard = (failure >= np.quantile(failure, 0.75)).astype(int)
    text = df["task_description"].astype(str)
    Xn, cols = feature_matrix(df); Xn = Xn[cols]
    rows = []
    pt, lo, hi = boot_ci(df["atdi_score"].to_numpy(), hard); rows.append(dict(method="full_atdi", auroc=pt, lo=lo, hi=hi))
    pt, lo, hi = boot_ci(rng_g.normal(size=len(df)), hard); rows.append(dict(method="random", auroc=pt, lo=lo, hi=hi))
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_t = cross_val_predict(make_pipeline(_tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced")), text, hard, cv=cv, method="predict_proba")[:, 1]
        pt_r = cross_val_predict(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1), Xn, hard, cv=cv, method="predict_proba")[:, 1]
    for nm, p in [("text_tfidf", pt_t), ("structural_rf", pt_r)]:
        pt, lo, hi = boot_ci(p, hard); rows.append(dict(method=nm, auroc=pt, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def main():
    feat, results, df = load()
    print(f"terminalbench: {len(df)} tasks, {results['model'].nunique()} agents, "
          f"mean ATDI {df['atdi_score'].mean():.1f}, mean failure {df['failure_rate'].mean():.2f}")
    feat.to_csv(OUT / "TB_features_with_atdi.csv", index=False)
    prediction(df).round(3).to_csv(OUT / "TB_prediction.csv", index=False)
    incremental(df).round(3).to_csv(OUT / "TB_incremental_value.csv", index=False)
    ablation(df).round(3).to_csv(OUT / "TB_weight_ablation.csv", index=False)
    mono, msumm = monotonicity(feat, results)
    mono.round(3).to_csv(OUT / "TB_capability_monotonicity.csv", index=False)
    msumm.round(3).to_csv(OUT / "TB_capability_monotonicity_summary.csv", index=False)
    ssum, ssig, nm = subset(feat, results, df)
    ssum.round(3).to_csv(OUT / "TB_subset_summary.csv", index=False)
    ssig.round(3).to_csv(OUT / "TB_subset_significance.csv", index=False)
    bootstrap(feat, results, df).round(3).to_csv(OUT / "TB_bootstrap_ci.csv", index=False)

    print("\n=== TB prediction (top) ===")
    print(prediction(df).round(3).head(10).to_string(index=False))
    print("\n=== TB incremental value ===")
    print(incremental(df).round(3).to_string(index=False))
    print("\n=== TB ablation ===")
    print(ablation(df).round(3).to_string(index=False))
    print("\n=== TB monotonicity summary ===")
    print(msumm.round(3).to_string(index=False))
    print(f"\n=== TB subset (M={nm}) significant-vs-random rows ===")
    print(ssig[ssig.beats_p05].round(3).to_string(index=False))
    print("\n=== TB bootstrap CI ===")
    print(bootstrap(feat, results, df).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
