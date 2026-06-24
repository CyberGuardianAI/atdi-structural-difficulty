#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from atdi.io import load_all_tasks, write_csv
from atdi.features import extract_structural_features
from atdi.difficulty import add_atdi
from atdi.diagnostics import coverage_table, feature_profile, cluster_and_redundancy
from atdi.plotting import save_difficulty_distribution, save_atdi_boxplot


def main():
    ap = argparse.ArgumentParser(description="Run task-only ATDI diagnostics on full metadata.")
    ap.add_argument("--data-dir", default="data/full")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out-dir", default="results/full_tasks_only")
    ap.add_argument("--figures-dir", default="figures/full_tasks_only")
    ap.add_argument("--clusters", type=int, default=0)
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir); fig_dir = Path(args.figures_dir)
    tasks = load_all_tasks(args.data_dir, datasets)
    features = add_atdi(extract_structural_features(tasks))
    coverage = coverage_table(features)
    profile = feature_profile(features)
    clusters = cluster_and_redundancy(features, n_clusters=(args.clusters or None))
    write_csv(features, out_dir / "features.csv")
    write_csv(coverage, out_dir / "coverage.csv")
    write_csv(profile, out_dir / "feature_profile.csv")
    write_csv(clusters, out_dir / "clusters_redundancy.csv")
    save_difficulty_distribution(features, fig_dir / "difficulty_distribution.png")
    save_atdi_boxplot(features, fig_dir / "atdi_boxplot.png")
    report = ["# Task-only ATDI Diagnostics", "", f"Datasets: {', '.join(datasets)}", f"Tasks/configurations: {len(features):,}", "", "## Coverage", "", coverage.to_markdown(index=False)]
    (out_dir / "report.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[OK] wrote diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
