#!/usr/bin/env python
"""Follow-up experiments for the major revision:

  #1 Incremental value of structure OVER text (within benchmark):
     text-only / structure-only / text+structure, plus a residualization test
     (does structure predict the part of failure that text cannot?).
  #4 Hard-task threshold sensitivity (median / tertile / quartile).
  #5 Per-feature importance (RF importance + standardized ridge |coef|).

Outputs to results/revision/: F1_incremental_value.csv, F4_threshold_sensitivity.csv,
F5_feature_importance.csv.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atdi.difficulty import add_atdi
from atdi.features import extract_structural_features, feature_matrix
from atdi.io import load_all_results, load_all_tasks
from atdi.prediction import aggregate_task_outcomes

SEED = 20260519
OUT = Path("results/revision")
TFIDF = dict(max_features=8000, ngram_range=(1, 2), min_df=1)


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
        a = roc_auc_score(y, p)
        return float(max(a, 1 - a))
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


def oof_pred(X, y, model):
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cross_val_predict(model, X, y, cv=cv)


def hard_label(failure, q):
    return (failure >= np.quantile(failure, q)).astype(int)


# --------------------------------------------------------------------------- #
def incremental_value(df, label):
    failure = df["failure_rate"].to_numpy(float)
    hard = hard_label(failure, 0.75)
    text = df["task_description"].astype(str)
    Xn, cols = feature_matrix(df)
    Xn = Xn[cols]

    rf_c = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    rf_r = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    txt_c = make_pipeline(_tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    txt_r = make_pipeline(_tfidf(), Ridge(alpha=1.0))

    auc_text = cv_auc(text, hard, txt_c)
    r2_text = cv_r2(text, failure, txt_r)
    auc_struct = cv_auc(Xn, hard, rf_c)
    r2_struct = cv_r2(Xn, failure, rf_r)

    both = df[["task_description"] + cols].copy()
    both["task_description"] = both["task_description"].astype(str)
    pre = ColumnTransformer([("txt", _tfidf(), "task_description"),
                             ("num", StandardScaler(), cols)])
    auc_both = cv_auc(both, hard, make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced")))
    r2_both = cv_r2(both, failure, make_pipeline(pre, Ridge(alpha=1.0)))

    # residualization: can structure explain the part of failure text misses?
    text_oof = oof_pred(text, failure, txt_r)
    resid = failure - text_oof
    r2_struct_on_resid = cv_r2(Xn, resid, rf_r)

    return dict(scope=label, n=len(df),
                auc_text=auc_text, auc_struct=auc_struct, auc_both=auc_both,
                d_auc_struct_over_text=auc_both - auc_text,
                r2_text=r2_text, r2_struct=r2_struct, r2_both=r2_both,
                d_r2_struct_over_text=r2_both - r2_text,
                r2_struct_on_text_residual=r2_struct_on_resid)


def threshold_sensitivity(df, label):
    failure = df["failure_rate"].to_numpy(float)
    text = df["task_description"].astype(str)
    Xn, cols = feature_matrix(df)
    Xn = Xn[cols]
    rf_c = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    txt_c = make_pipeline(_tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    rng = np.random.default_rng(SEED)
    rows = []
    for qname, q in [("median_0.50", 0.50), ("tertile_0.67", 2/3), ("quartile_0.75", 0.75)]:
        hard = hard_label(failure, q)

        def auc_scalar(s):
            s = np.asarray(s, float)
            if len(np.unique(hard)) < 2 or np.std(s) == 0:
                return np.nan
            a = roc_auc_score(hard, s)
            return float(max(a, 1 - a))
        rows.append(dict(scope=label, threshold=qname, prevalence=float(hard.mean()),
                         full_atdi=auc_scalar(df["atdi_score"]),
                         best_scalar=max(auc_scalar(df.get("min_required_steps", 0)),
                                         auc_scalar(df.get("search_burden", 0)),
                                         auc_scalar(df.get("safety_exposure", 0))),
                         structural_rf=cv_auc(Xn, hard, rf_c),
                         text_tfidf=cv_auc(text, hard, txt_c),
                         random=auc_scalar(rng.normal(size=len(df)))))
    return rows


def feature_importance(df, label):
    failure = df["failure_rate"].to_numpy(float)
    Xn, cols = feature_matrix(df)
    Xn = Xn[cols]
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(Xn, failure)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xn, failure)
    coef = np.abs(ridge.named_steps["ridge"].coef_)
    imp = pd.DataFrame({"scope": label, "feature": cols,
                        "rf_importance": rf.feature_importances_,
                        "ridge_abs_coef": coef})
    imp["rf_importance"] = imp["rf_importance"].round(4)
    imp["ridge_abs_coef"] = imp["ridge_abs_coef"].round(4)
    return imp.sort_values("rf_importance", ascending=False)


def build_frames():
    frames = {}
    tasks = load_all_tasks("data/full", ["swebench_verified", "agentdojo"])
    res = load_all_results("data/full", ["swebench_verified", "agentdojo"])
    feat = add_atdi(extract_structural_features(tasks))
    df = feat.merge(aggregate_task_outcomes(res), on="task_id", how="inner")
    frames["swebench"] = df[df.benchmark == "swebench_verified"].copy()
    frames["agentdojo"] = df[df.benchmark == "agentdojo"].copy()
    wt = pd.read_csv("data/full/web_arb/web_raw_tasks.csv")
    wr = pd.read_csv("data/full/web_arb/web_raw_results.csv")
    wf = add_atdi(extract_structural_features(wt)).merge(
        wt[["task_id", "benchmark"]].rename(columns={"benchmark": "b2"}), on="task_id", how="left")
    wf["benchmark"] = wf["b2"]
    wdf = wf.merge(aggregate_task_outcomes(wr), on="task_id", how="inner")
    for b in ["webarena", "workarena", "visualwebarena"]:
        g = wdf[wdf.benchmark == b].copy()
        if len(g) >= 30:
            frames[b] = g
    return frames


def main():
    frames = build_frames()
    incr, thr, imp = [], [], []
    for label, df in frames.items():
        print("  ", label, len(df))
        incr.append(incremental_value(df, label))
        thr += threshold_sensitivity(df, label)
        imp.append(feature_importance(df, label))
    pd.DataFrame(incr).round(3).to_csv(OUT / "F1_incremental_value.csv", index=False)
    pd.DataFrame(thr).round(3).to_csv(OUT / "F4_threshold_sensitivity.csv", index=False)
    pd.concat(imp, ignore_index=True).to_csv(OUT / "F5_feature_importance.csv", index=False)
    print("\n=== F1 incremental value ===")
    print(pd.DataFrame(incr).round(3).to_string(index=False))
    print("\n=== F4 threshold sensitivity ===")
    print(pd.DataFrame(thr).round(3).to_string(index=False))
    print("\n=== F5 top features (pooled view) ===")
    allimp = pd.concat(imp, ignore_index=True)
    top = (allimp.groupby("feature")["rf_importance"].mean()
           .sort_values(ascending=False).head(8))
    print(top.round(3).to_string())


if __name__ == "__main__":
    main()
