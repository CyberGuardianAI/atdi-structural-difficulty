#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from atdi.io import load_all_tasks, load_all_results, write_csv
from atdi.features import extract_structural_features
from atdi.difficulty import add_atdi
from atdi.subset import evaluate_subset_baselines
from atdi.plotting import save_subset_fidelity


def main():
    ap = argparse.ArgumentParser(description="Run subset-selection baseline comparison for leaderboard fidelity.")
    ap.add_argument("--data-dir", default="data/full")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--subset-sizes", default="16,32,64,128,256")
    ap.add_argument("--random-repeats", type=int, default=500)
    ap.add_argument("--official-subset", default=None, help="Optional CSV with task_id column, e.g., WebArena-Verified Hard.")
    ap.add_argument("--out-dir", default="results/full_subset_baselines")
    ap.add_argument("--figures-dir", default="figures/full_subset_baselines")
    ap.add_argument("--seed", type=int, default=20260519)
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    sizes = [int(x) for x in args.subset_sizes.split(",") if x.strip()]
    tasks = load_all_tasks(args.data_dir, datasets)
    results = load_all_results(args.data_dir, datasets)
    features = add_atdi(extract_structural_features(tasks))
    subset_summary, selected_tasks, full_lb = evaluate_subset_baselines(
        features, results, sizes, random_repeats=args.random_repeats,
        random_state=args.seed, official_subset_path=args.official_subset,
    )
    out_dir = Path(args.out_dir); fig_dir = Path(args.figures_dir)
    write_csv(subset_summary, out_dir / "subset_baseline_summary.csv")
    write_csv(selected_tasks, out_dir / "selected_tasks.csv")
    write_csv(full_lb, out_dir / "leaderboard_full.csv")
    save_subset_fidelity(subset_summary, fig_dir / "subset_fidelity_spearman.png", metric="spearman_rank")
    save_subset_fidelity(subset_summary, fig_dir / "subset_fidelity_topk.png", metric="topk_overlap")
    report = ["# Subset Selection Baseline Comparison", "", f"Datasets: {', '.join(datasets)}", f"Outcome rows: {len(results):,}", "", "## Mean fidelity", "", subset_summary.groupby(["method", "subset_size"])[["spearman_rank", "kendall_rank", "topk_overlap", "score_mae"]].mean().reset_index().to_markdown(index=False)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[OK] wrote subset baselines to {out_dir}")


if __name__ == "__main__":
    main()
