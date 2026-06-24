#!/usr/bin/env python
"""Bootstrap 95% CIs for hard-task AUROC, per scope.

For scalar predictors (full ATDI, single scalars, random) AUROC is a direct
function of (score, label); for supervised predictors (text TF-IDF, structural
RF) we first take cross-validated out-of-fold predictions, then bootstrap AUROC
over tasks. Orientation is fixed on the full sample so larger == better.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atdi.difficulty import add_atdi
from atdi.features import extract_structural_features, feature_matrix
from atdi.prediction import aggregate_task_outcomes

SEED = 20260519
OUT = Path("results/revision")
rng_global = np.random.default_rng(SEED)


def oof_proba(X, y, kind):
    y = np.asarray(y, int)
    mc = int(np.bincount(y).min())
    if mc < 2:
        return None
    cv = StratifiedKFold(n_splits=min(5, mc), shuffle=True, random_state=SEED)
    if kind == "text":
        pipe = make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    elif kind == "rf":
        pipe = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                      random_state=SEED, n_jobs=-1)
    try:
        return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    except Exception:
        return None


def boot_ci(score, hard, n=2000):
    score = np.asarray(score, float)
    hard = np.asarray(hard, int)
    if len(np.unique(hard)) < 2 or np.nanstd(score) == 0:
        return (np.nan, np.nan, np.nan)
    base = roc_auc_score(hard, score)
    if base < 0.5:           # fix orientation
        score = -score
    pt = roc_auc_score(hard, score)
    idx = np.arange(len(score))
    boots = []
    rng = np.random.default_rng(SEED)
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(hard[b])) < 2:
            continue
        boots.append(roc_auc_score(hard[b], score[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (float(pt), float(lo), float(hi))


def scope_rows(df, label, text_col="task_description"):
    thr = df["failure_rate"].quantile(0.75)
    hard = (df["failure_rate"] >= thr).astype(int).to_numpy()
    rows = []
    pt, lo, hi = boot_ci(df["atdi_score"].to_numpy(), hard)
    rows.append(dict(scope=label, method="full_atdi", n=len(df), auroc=pt, lo=lo, hi=hi))
    # random control
    pt, lo, hi = boot_ci(rng_global.normal(size=len(df)), hard)
    rows.append(dict(scope=label, method="random", n=len(df), auroc=pt, lo=lo, hi=hi))
    # supervised text + rf (OOF)
    if text_col in df.columns:
        p = oof_proba(df[text_col].astype(str), hard, "text")
        if p is not None:
            pt, lo, hi = boot_ci(p, hard)
            rows.append(dict(scope=label, method="text_tfidf", n=len(df), auroc=pt, lo=lo, hi=hi))
    X, cols = feature_matrix(df)
    if cols:
        p = oof_proba(X[cols], hard, "rf")
        if p is not None:
            pt, lo, hi = boot_ci(p, hard)
            rows.append(dict(scope=label, method="structural_rf", n=len(df), auroc=pt, lo=lo, hi=hi))
    return rows


def main():
    # SWE-bench + AgentDojo
    from atdi.io import load_all_tasks, load_all_results
    tasks = load_all_tasks("data/full", ["swebench_verified", "agentdojo"])
    results = load_all_results("data/full", ["swebench_verified", "agentdojo"])
    feat = add_atdi(extract_structural_features(tasks))
    for c in ["agentdojo_case_type"]:
        if c in tasks.columns:
            feat = feat.merge(tasks[["task_id", c]], on="task_id", how="left")
    df = feat.merge(aggregate_task_outcomes(results), on="task_id", how="inner")

    rows = []
    rows += scope_rows(df, "pooled")
    rows += scope_rows(df[df.benchmark == "swebench_verified"], "swebench")
    ad = df[df.benchmark == "agentdojo"]
    rows += scope_rows(ad, "agentdojo")
    rows += scope_rows(ad[ad.agentdojo_case_type == "security_case"], "agentdojo_security")
    rows += scope_rows(ad[ad.agentdojo_case_type == "user_only"], "agentdojo_user_only")

    # Web
    wt = pd.read_csv("data/full/web_arb/web_raw_tasks.csv")
    wr = pd.read_csv("data/full/web_arb/web_raw_results.csv")
    wf = add_atdi(extract_structural_features(wt)).merge(
        wt[["task_id", "benchmark"]].rename(columns={"benchmark": "b2"}), on="task_id", how="left")
    wf["benchmark"] = wf["b2"]
    wdf = wf.merge(aggregate_task_outcomes(wr), on="task_id", how="inner")
    for b, lbl in [("webarena", "webarena"), ("workarena", "workarena"),
                   ("visualwebarena", "visualwebarena")]:
        g = wdf[wdf.benchmark == b]
        if len(g) >= 20:
            rows += scope_rows(g, lbl)

    out = pd.DataFrame(rows)
    out[["auroc", "lo", "hi"]] = out[["auroc", "lo", "hi"]].round(3)
    out.to_csv(OUT / "bootstrap_auroc_ci.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
