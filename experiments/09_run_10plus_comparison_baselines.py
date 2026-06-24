#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import pairwise_distances
import matplotlib.pyplot as plt

from atdi.io import load_all_tasks, load_all_results, write_csv
from atdi.features import extract_structural_features, feature_matrix
from atdi.difficulty import add_atdi, add_unweighted_atdi
from atdi.prediction import aggregate_task_outcomes
from atdi.subset import leaderboard, ranking_fidelity


def _corr(x, y, kind='spearman') -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    fn = spearmanr if kind == 'spearman' else kendalltau
    return float(fn(x, y).correlation)


def _oriented_auc(score, hard_label) -> float:
    score = np.asarray(score, dtype=float)
    y = np.asarray(hard_label, dtype=int)
    if len(np.unique(y)) < 2 or np.nanstd(score) == 0:
        return np.nan
    try:
        auc = float(roc_auc_score(y, score))
        return max(auc, 1.0 - auc)
    except Exception:
        return np.nan


def _cv_regression(X, y, model, random_state=20260519, n_splits=5):
    n = len(y)
    if n < 5:
        return np.nan, np.nan
    cv = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=random_state)
    try:
        pred = cross_val_predict(model, X, y, cv=cv)
        rmse = mean_squared_error(y, pred, squared=False)
        return float(r2_score(y, pred)), float(rmse)
    except TypeError:
        # Older sklearn may not support squared=False.
        pred = cross_val_predict(model, X, y, cv=cv)
        rmse = np.sqrt(mean_squared_error(y, pred))
        return float(r2_score(y, pred)), float(rmse)
    except Exception:
        return np.nan, np.nan


def _cv_auc(X, y, model, random_state=20260519, n_splits=5):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan
    min_class = int(np.bincount(y).min())
    if min_class < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=min(n_splits, min_class), shuffle=True, random_state=random_state)
    try:
        pred = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
        return float(roc_auc_score(y, pred))
    except Exception:
        return np.nan


def _scalar_row(name, score, failure, hard_label, input_type='scalar_proxy', note=''):
    score = np.asarray(score, dtype=float)
    return {
        'method': name,
        'method_family': input_type,
        'uses_outcome_labels_for_selection_or_training': False,
        'n_tasks': len(failure),
        'spearman_with_failure': _corr(score, failure, 'spearman'),
        'kendall_with_failure': _corr(score, failure, 'kendall'),
        'hard_task_auc_oriented': _oriented_auc(score, hard_label),
        'cv_r2': np.nan,
        'cv_rmse': np.nan,
        'notes': note,
    }


def _supervised_row(name, X, failure, hard_label, reg_model, cls_model, input_type='supervised_predictor', note='', random_state=20260519):
    r2, rmse = _cv_regression(X, failure, reg_model, random_state=random_state)
    auc = _cv_auc(X, hard_label, cls_model, random_state=random_state)
    return {
        'method': name,
        'method_family': input_type,
        'uses_outcome_labels_for_selection_or_training': True,
        'n_tasks': len(failure),
        'spearman_with_failure': np.nan,
        'kendall_with_failure': np.nan,
        'hard_task_auc_oriented': auc,
        'cv_r2': r2,
        'cv_rmse': rmse,
        'notes': note,
    }


def run_prediction_10plus(features: pd.DataFrame, results: pd.DataFrame, random_state: int = 20260519):
    task_out = aggregate_task_outcomes(results)
    df = features.merge(task_out, on='task_id', how='inner')
    if df.empty:
        raise ValueError('No overlap between features and results by task_id')
    hard_threshold = df['failure_rate'].quantile(0.75)
    df['hard_label'] = (df['failure_rate'] >= hard_threshold).astype(int)
    failure = df['failure_rate'].to_numpy(float)
    hard = df['hard_label'].to_numpy(int)

    rows = []
    scalar_map = {
        'random_score_control': np.random.default_rng(random_state).normal(size=len(df)),
        'instruction_length_only': df.get('instruction_length_tokens', pd.Series(0, index=df.index)),
        'constraint_count_only': df.get('num_constraints', pd.Series(0, index=df.index)),
        'tool_count_only': df.get('num_tools', pd.Series(0, index=df.index)),
        'read_write_tool_ratio': (df.get('num_write_tools', pd.Series(0, index=df.index)).astype(float) + 1.0) / (df.get('num_read_tools', pd.Series(0, index=df.index)).astype(float) + 1.0),
        'step_count_only': df.get('min_required_steps', pd.Series(0, index=df.index)),
        'dependency_depth_only': df.get('dependency_depth', pd.Series(0, index=df.index)),
        'branching_factor_only': df.get('branching_factor', pd.Series(0, index=df.index)),
        'memory_burden_only': df.get('memory_items', df.get('memory_burden', pd.Series(0, index=df.index))),
        'search_burden_only': df.get('search_burden', pd.Series(0, index=df.index)),
        'safety_exposure_only': df.get('safety_exposure', pd.Series(0, index=df.index)),
        'full_atdi': df.get('atdi_score', pd.Series(0, index=df.index)),
    }
    numeric_df, numeric_cols = feature_matrix(df)
    if numeric_cols:
        df['unweighted_structural_index'] = add_unweighted_atdi(df, numeric_cols)
        scalar_map['unweighted_structural_index'] = df['unweighted_structural_index']
        no_safety_cols = [c for c in numeric_cols if c not in {'safety_exposure', 'num_untrusted_sources', 'num_high_impact_sinks', 'source_sink_paths'}]
        if no_safety_cols:
            tmp = df.copy()
            tmp['atdi_without_safety'] = add_unweighted_atdi(tmp, no_safety_cols)
            scalar_map['atdi_without_safety'] = tmp['atdi_without_safety']
    for name, score in scalar_map.items():
        rows.append(_scalar_row(name, score, failure, hard))

    # Supervised structural predictors.
    if numeric_cols:
        X = numeric_df[numeric_cols]
        rows.append(_supervised_row(
            'structural_ridge', X, failure, hard,
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
            note='supervised structural features with linear models', random_state=random_state))
        rows.append(_supervised_row(
            'structural_random_forest', X, failure, hard,
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
            note='supervised structural features with random forests', random_state=random_state))
        rows.append(_supervised_row(
            'structural_gradient_boosting', X, failure, hard,
            GradientBoostingRegressor(random_state=random_state),
            GradientBoostingClassifier(random_state=random_state),
            note='supervised structural features with gradient boosting', random_state=random_state))

    # Metadata-only baseline.
    meta_cols = [c for c in ['benchmark', 'domain', 'task_family'] if c in df.columns]
    if meta_cols:
        enc = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), meta_cols)])
        rows.append(_supervised_row(
            'metadata_only', df[meta_cols], failure, hard,
            make_pipeline(enc, Ridge(alpha=1.0)),
            make_pipeline(enc, LogisticRegression(max_iter=2000, class_weight='balanced')),
            input_type='supervised_metadata_predictor',
            note='controls for benchmark/domain/family bias', random_state=random_state))

    # Text-only baseline.
    if 'task_description' in df.columns:
        text = df['task_description'].astype(str)
        rows.append(_supervised_row(
            'text_tfidf', text, failure, hard,
            make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1), Ridge(alpha=1.0)),
            make_pipeline(TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=2000, class_weight='balanced')),
            input_type='supervised_text_predictor',
            note='controls for textual/template artifacts', random_state=random_state))

    summary = pd.DataFrame(rows).sort_values(['hard_task_auc_oriented', 'spearman_with_failure'], ascending=[False, False])
    return summary, df


def _group_balanced(df, k, group_cols, rng):
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    groups = [(key, g) for key, g in df.groupby(group_cols, observed=True) if len(g) > 0]
    if not groups:
        return rng.choice(df.task_id.to_numpy(), size=min(k, len(df)), replace=False).tolist()
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    quotas = np.floor(k * sizes / sizes.sum()).astype(int)
    order = np.argsort(-sizes)
    i = 0
    while quotas.sum() < k:
        j = int(order[i % len(order)])
        if quotas[j] < len(groups[j][1]):
            quotas[j] += 1
        i += 1
        if i > 100000:
            break
    ids = []
    for (_, g), q in zip(groups, quotas):
        q = min(int(q), len(g))
        if q > 0:
            ids.extend(rng.choice(g.task_id.to_numpy(), size=q, replace=False).tolist())
    if len(ids) < k:
        rem = df[~df.task_id.isin(ids)]
        if len(rem):
            ids.extend(rng.choice(rem.task_id.to_numpy(), size=min(k-len(ids), len(rem)), replace=False).tolist())
    return ids[:k]


def _kcenter(df, k):
    if len(df) <= k:
        return df.task_id.tolist()
    X, cols = feature_matrix(df, extra_exclude=[])
    if X.shape[1] == 0:
        return df.head(k).task_id.tolist()
    xs = StandardScaler().fit_transform(X)
    center = xs.mean(axis=0, keepdims=True)
    selected = [int(np.argmin(pairwise_distances(xs, center).ravel()))]
    dist = pairwise_distances(xs, xs[[selected[0]]]).ravel()
    while len(selected) < k:
        nxt = int(np.argmax(dist))
        selected.append(nxt)
        dist = np.minimum(dist, pairwise_distances(xs, xs[[nxt]]).ravel())
    return df.iloc[selected].task_id.tolist()


def _difficulty_bins(df):
    out = df.copy()
    if 'difficulty_bin' not in out.columns:
        out['difficulty_bin'] = pd.qcut(out['atdi_score'].rank(method='first'), q=4, labels=['easy','medium','hard','extreme'])
    return out


def _passrate_median(df, k):
    d = df.copy()
    d['distance_to_half'] = (d['mean_success'] - 0.5).abs()
    return d.sort_values(['distance_to_half', 'task_id']).head(k).task_id.tolist()


def _mid_range(df, k):
    d = df.copy()
    d['distance_to_half'] = (d['mean_success'] - 0.5).abs()
    cand = d[(d.mean_success >= 0.30) & (d.mean_success <= 0.70)].sort_values(['distance_to_half', 'task_id'])
    ids = cand.head(k).task_id.tolist()
    if len(ids) < k:
        ids.extend(d[~d.task_id.isin(ids)].sort_values(['distance_to_half', 'task_id']).head(k-len(ids)).task_id.tolist())
    return ids[:k]


def _atdi_stratified(df, k, rng):
    d = df.copy()
    d['atdi_decile'] = pd.qcut(d.atdi_score.rank(method='first'), q=min(10, max(2, len(d)//5)), labels=False, duplicates='drop')
    return _group_balanced(d, k, 'atdi_decile', rng)


def _atdi_median(df, k):
    d = df.copy()
    med = d.atdi_score.median()
    d['dist_to_median_atdi'] = (d.atdi_score - med).abs()
    return d.sort_values(['dist_to_median_atdi', 'task_id']).head(k).task_id.tolist()


def _atdi_top_hard(df, k):
    return df.sort_values(['atdi_score', 'task_id'], ascending=[False, True]).head(k).task_id.tolist()


def _atdi_top_easy(df, k):
    return df.sort_values(['atdi_score', 'task_id'], ascending=[True, True]).head(k).task_id.tolist()


def _entropy_oracle(df, k):
    d = df.copy()
    p = d.mean_success.clip(1e-9, 1 - 1e-9)
    d['outcome_entropy'] = -(p*np.log2(p) + (1-p)*np.log2(1-p))
    return d.sort_values(['outcome_entropy', 'task_id'], ascending=[False, True]).head(k).task_id.tolist()


def _hybrid(df, k):
    d = _difficulty_bins(df)
    selected = []
    for _, g in d.groupby(['benchmark', 'difficulty_bin'], observed=True):
        # quota is assigned globally by reusing group-balanced logic on benchmark+difficulty; then choose diverse examples inside cells.
        pass
    # Simpler robust implementation: first stratify by benchmark+difficulty, then run k-center over the preselected pool if oversized.
    rng = np.random.default_rng(20260519)
    pre = _group_balanced(d, min(max(k*3, k), len(d)), ['benchmark', 'difficulty_bin'], rng)
    pool = d[d.task_id.isin(pre)].reset_index(drop=True)
    return _kcenter(pool, min(k, len(pool)))


def _load_official_subset(path, task_metrics, k):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    s = pd.read_csv(p)
    if 'task_id' not in s.columns:
        return None
    valid = set(task_metrics.task_id.astype(str))
    ids = [x for x in s.task_id.astype(str).tolist() if x in valid]
    return ids[:k]


def run_subset_10plus(features, results, subset_sizes, random_repeats=500, random_state=20260519, official_subset=None, top_k=3):
    task_out = aggregate_task_outcomes(results)
    df = features.merge(task_out, on='task_id', how='inner')
    df = _difficulty_bins(df)
    if df.empty:
        raise ValueError('No overlap between features and results by task_id')
    full_lb = leaderboard(results, df.task_id.tolist())
    rng = np.random.default_rng(random_state)
    rows, selected = [], []

    for k in subset_sizes:
        k = min(int(k), len(df))
        deterministic = {
            'passrate_median': _passrate_median(df, k),
            'mid_range_30_70': _mid_range(df, k),
            'atdi_stratified': _atdi_stratified(df, k, rng),
            'atdi_median_difficulty': _atdi_median(df, k),
            'atdi_top_hard': _atdi_top_hard(df, k),
            'atdi_top_easy': _atdi_top_easy(df, k),
            'structure_kcenter': _kcenter(df.reset_index(drop=True), k),
            'hybrid_structure_difficulty': _hybrid(df.reset_index(drop=True), k),
            'outcome_entropy_oracle': _entropy_oracle(df, k),
        }
        official = _load_official_subset(official_subset, df, k)
        if official and len(official) >= 2:
            deterministic['official_subset'] = official
        for method, ids in deterministic.items():
            lb = leaderboard(results, ids)
            rows.append({'method': method, 'subset_size': len(ids), 'repeat': 0, 'is_random_repeat': False, **ranking_fidelity(full_lb, lb, top_k=top_k)})
            selected.extend({'method': method, 'subset_size': len(ids), 'task_id': tid} for tid in ids)
        for rep in range(random_repeats):
            random_methods = {
                'random': rng.choice(df.task_id.to_numpy(), size=k, replace=False).tolist(),
                'benchmark_balanced_random': _group_balanced(df, k, ['benchmark'], rng),
                'difficulty_stratified_random': _group_balanced(df, k, ['difficulty_bin'], rng),
                'benchmark_difficulty_balanced': _group_balanced(df, k, ['benchmark', 'difficulty_bin'], rng),
                'family_balanced_random': _group_balanced(df, k, ['task_family'], rng) if 'task_family' in df.columns else rng.choice(df.task_id.to_numpy(), size=k, replace=False).tolist(),
            }
            for method, ids in random_methods.items():
                lb = leaderboard(results, ids)
                rows.append({'method': method, 'subset_size': len(ids), 'repeat': rep, 'is_random_repeat': True, **ranking_fidelity(full_lb, lb, top_k=top_k)})
    all_rows = pd.DataFrame(rows)
    summary = all_rows.groupby(['method', 'subset_size']).agg(
        spearman_rank_mean=('spearman_rank', 'mean'),
        spearman_rank_std=('spearman_rank', 'std'),
        kendall_rank_mean=('kendall_rank', 'mean'),
        topk_overlap_mean=('topk_overlap', 'mean'),
        score_mae_mean=('score_mae', 'mean'),
        n_repeats=('spearman_rank', 'count'),
    ).reset_index().sort_values(['subset_size', 'spearman_rank_mean'], ascending=[True, False])
    return all_rows, summary, pd.DataFrame(selected), full_lb


def _taxonomy(pred_summary, subset_summary):
    rows = []
    methods = set(pred_summary.method.astype(str).tolist()) | set(subset_summary.method.astype(str).tolist())
    recent = {
        'mid_range_30_70': 'Recent outcome-aware benchmark reduction baseline: selects tasks with historical pass rate in [0.3, 0.7].',
        'official_subset': 'Benchmark-provided subset baseline where available, e.g., WebArena-Verified Hard.',
        'safety_exposure_only': 'Agent safety/tool-use exposure diagnostic axis inspired by recent tool-agent safety benchmarks.',
    }
    for m in sorted(methods):
        if m in recent:
            origin = recent[m]
            lit = 'recent_literature_or_benchmark_baseline'
        elif m in {'full_atdi','atdi_without_safety','unweighted_structural_index','hybrid_structure_difficulty','atdi_stratified','atdi_median_difficulty','atdi_top_hard','atdi_top_easy'}:
            origin = 'ATDI method variant or ablation in this paper.'
            lit = 'this_paper_or_ablation'
        elif m in {'outcome_entropy_oracle'}:
            origin = 'Oracle upper bound using outcome labels; not deployable without historical outcomes.'
            lit = 'oracle_upper_bound'
        else:
            origin = 'Classical/simple control baseline for experimental validity.'
            lit = 'control_baseline'
        rows.append({'method': m, 'comparison_class': lit, 'role_or_origin': origin})
    return pd.DataFrame(rows)


def _plot_bar(df, value_col, out_path, title, top=16):
    if df.empty or value_col not in df.columns:
        return
    s = df.sort_values(value_col, ascending=False).head(top).iloc[::-1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, max(4, 0.28*len(s))))
    plt.barh(s['method'], s[value_col])
    plt.xlabel(value_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _plot_subset(summary, out_path):
    if summary.empty:
        return
    keep = ['random','benchmark_balanced_random','difficulty_stratified_random','benchmark_difficulty_balanced','mid_range_30_70','passrate_median','structure_kcenter','hybrid_structure_difficulty','outcome_entropy_oracle']
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    for m in keep:
        s = summary[summary.method == m].sort_values('subset_size')
        if len(s):
            plt.plot(s.subset_size, s.spearman_rank_mean, marker='o', label=m)
    plt.xscale('log', base=2)
    plt.xlabel('Subset size')
    plt.ylabel('Spearman rank fidelity')
    plt.title('Subset selection baseline comparison')
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description='Run 10+ prediction and subset-selection comparison baselines for ATDI.')
    ap.add_argument('--data-dir', default='data/full')
    ap.add_argument('--datasets', required=True, help='Comma-separated datasets with raw_tasks.csv and raw_results.csv')
    ap.add_argument('--out-dir', default='results/full_10plus_comparisons')
    ap.add_argument('--figures-dir', default='figures/full_10plus_comparisons')
    ap.add_argument('--subset-sizes', default='16,32,64,128,256')
    ap.add_argument('--random-repeats', type=int, default=500)
    ap.add_argument('--seed', type=int, default=20260519)
    ap.add_argument('--official-subset', default=None)
    ap.add_argument('--mode', choices=['prediction','subset','both'], default='both')
    args = ap.parse_args()

    datasets = [x.strip() for x in args.datasets.split(',') if x.strip()]
    out_dir = Path(args.out_dir); fig_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_all_tasks(args.data_dir, datasets)
    results = load_all_results(args.data_dir, datasets)
    features = add_atdi(extract_structural_features(tasks))
    write_csv(features, out_dir / 'features.csv')
    write_csv(results, out_dir / 'raw_results_used.csv')

    pred_summary = pd.DataFrame()
    subset_summary = pd.DataFrame()
    subset_all = pd.DataFrame()
    selected = pd.DataFrame()
    full_lb = pd.DataFrame()

    if args.mode in {'prediction','both'}:
        pred_summary, task_metrics = run_prediction_10plus(features, results, random_state=args.seed)
        write_csv(task_metrics, out_dir / 'task_metrics.csv')
        write_csv(pred_summary, out_dir / 'rq1_rq2_10plus_prediction_baselines.csv')
        _plot_bar(pred_summary, 'hard_task_auc_oriented', fig_dir / 'prediction_auc.png', 'RQ1/RQ2 prediction baselines')
        _plot_bar(pred_summary, 'spearman_with_failure', fig_dir / 'prediction_spearman.png', 'Scalar correlation with failure')

    if args.mode in {'subset','both'}:
        subset_sizes = [int(x) for x in args.subset_sizes.split(',') if x.strip()]
        subset_all, subset_summary, selected, full_lb = run_subset_10plus(
            features, results, subset_sizes=subset_sizes, random_repeats=args.random_repeats,
            random_state=args.seed, official_subset=args.official_subset)
        write_csv(subset_all, out_dir / 'rq4_10plus_subset_baselines_all_repeats.csv')
        write_csv(subset_summary, out_dir / 'rq4_10plus_subset_baselines_summary.csv')
        write_csv(selected, out_dir / 'rq4_selected_tasks_by_method.csv')
        write_csv(full_lb, out_dir / 'leaderboard_full.csv')
        _plot_subset(subset_summary, fig_dir / 'subset_fidelity_spearman.png')

    taxonomy = _taxonomy(pred_summary, subset_summary)
    write_csv(taxonomy, out_dir / 'baseline_method_taxonomy.csv')
    manifest = {
        'datasets': datasets,
        'n_tasks_loaded': int(len(tasks)),
        'n_feature_rows': int(len(features)),
        'n_result_rows': int(len(results)),
        'n_prediction_methods': int(pred_summary.method.nunique()) if not pred_summary.empty else 0,
        'n_subset_methods': int(subset_summary.method.nunique()) if not subset_summary.empty else 0,
        'subset_sizes': args.subset_sizes,
        'random_repeats': args.random_repeats,
        'official_subset': args.official_subset,
        'seed': args.seed,
    }
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    report = ['# ATDI 10+ Baseline Comparison', '', '## Run manifest', '', '```json', json.dumps(manifest, indent=2), '```', '']
    if not pred_summary.empty:
        report += ['## RQ1/RQ2 prediction baselines', '', pred_summary.to_markdown(index=False), '']
    if not subset_summary.empty:
        report += ['## RQ4 subset-selection baselines', '', subset_summary.to_markdown(index=False), '']
    report += ['## Method taxonomy', '', taxonomy.to_markdown(index=False), '']
    (out_dir / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'[OK] wrote 10+ comparison baselines to {out_dir}')


if __name__ == '__main__':
    main()
