#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from atdi.io import load_all_tasks, load_all_results, write_csv
from atdi.features import extract_structural_features
from atdi.difficulty import add_atdi
from atdi.prediction import outcome_prediction_baselines, permutation_importance_table
from atdi.plotting import save_baseline_bar


def main():
    ap = argparse.ArgumentParser(description="Run outcome-label prediction baselines.")
    ap.add_argument("--data-dir", default="data/full")
    ap.add_argument("--datasets", required=True, help="Datasets with raw_tasks.csv and raw_results.csv")
    ap.add_argument("--out-dir", default="results/full_outcome_baselines")
    ap.add_argument("--figures-dir", default="figures/full_outcome_baselines")
    ap.add_argument("--seed", type=int, default=20260519)
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir); fig_dir = Path(args.figures_dir)
    tasks = load_all_tasks(args.data_dir, datasets)
    results = load_all_results(args.data_dir, datasets)
    features = add_atdi(extract_structural_features(tasks))
    summary, task_metrics = outcome_prediction_baselines(features, results, random_state=args.seed)
    importance = permutation_importance_table(task_metrics, random_state=args.seed)
    write_csv(features, out_dir / "features.csv")
    write_csv(task_metrics, out_dir / "task_metrics.csv")
    write_csv(summary, out_dir / "baseline_summary.csv")
    write_csv(importance, out_dir / "feature_importance.csv")
    save_baseline_bar(summary, "spearman_failure", fig_dir / "baseline_spearman.png")
    save_baseline_bar(summary, "logit_hard_auc", fig_dir / "baseline_auc.png")
    save_baseline_bar(summary, "ridge_cv_r2", fig_dir / "baseline_r2.png")
    report = ["# Outcome Baseline Comparison", "", f"Datasets: {', '.join(datasets)}", f"Outcome rows: {len(results):,}", "", summary.to_markdown(index=False)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[OK] wrote outcome baselines to {out_dir}")


if __name__ == "__main__":
    main()
