#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]):
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Run full ATDI pipeline: extract, audit, task-only diagnostics, outcome and subset baselines if results exist.")
    ap.add_argument("--datasets", default="webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob")
    ap.add_argument("--data-dir", default="data/full")
    ap.add_argument("--results-root", default="results/full_pipeline")
    ap.add_argument("--figures-root", default="figures/full_pipeline")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--webarena-json", default=None)
    ap.add_argument("--workarena-path", default=None)
    ap.add_argument("--agentdojo-path", default=None)
    ap.add_argument("--swebench-dataset", default="SWE-bench/SWE-bench_Verified")
    ap.add_argument("--assistantbench-dataset", default="AssistantBench/AssistantBench")
    ap.add_argument("--outcome-datasets", default="swebench_verified", help="Datasets with raw_results.csv available for RQ1/RQ2/RQ4.")
    ap.add_argument("--subset-sizes", default="16,32,64,128,256")
    ap.add_argument("--random-repeats", type=int, default=500)
    args = ap.parse_args()
    py = sys.executable
    datasets = args.datasets
    if not args.skip_extract:
        cmd = [py, "experiments/01_prepare_full_datasets.py", "--datasets", datasets, "--out-dir", args.data_dir,
               "--swebench-dataset", args.swebench_dataset, "--assistantbench-dataset", args.assistantbench_dataset]
        if args.webarena_json: cmd += ["--webarena-json", args.webarena_json]
        if args.workarena_path: cmd += ["--workarena-path", args.workarena_path]
        if args.agentdojo_path: cmd += ["--agentdojo-path", args.agentdojo_path]
        if args.continue_on_error: cmd += ["--continue-on-error"]
        run(cmd)
    run([py, "experiments/02_audit_full_coverage.py", "--data-dir", args.data_dir, "--datasets", datasets, "--out-dir", str(Path(args.results_root) / "audit")])
    run([py, "experiments/03_run_tasks_only_diagnostics.py", "--data-dir", args.data_dir, "--datasets", datasets,
         "--out-dir", str(Path(args.results_root) / "tasks_only"), "--figures-dir", str(Path(args.figures_root) / "tasks_only")])
    outcome_datasets = [x.strip() for x in args.outcome_datasets.split(",") if x.strip()]
    have_results = all((Path(args.data_dir) / ds / "raw_results.csv").exists() for ds in outcome_datasets)
    if have_results and outcome_datasets:
        od = ",".join(outcome_datasets)
        run([py, "experiments/06_run_outcome_baselines.py", "--data-dir", args.data_dir, "--datasets", od,
             "--out-dir", str(Path(args.results_root) / "outcome_baselines"), "--figures-dir", str(Path(args.figures_root) / "outcome_baselines")])
        run([py, "experiments/07_run_subset_baselines.py", "--data-dir", args.data_dir, "--datasets", od,
             "--subset-sizes", args.subset_sizes, "--random-repeats", str(args.random_repeats),
             "--out-dir", str(Path(args.results_root) / "subset_baselines"), "--figures-dir", str(Path(args.figures_root) / "subset_baselines")])
    else:
        print("[INFO] raw_results.csv missing for outcome_datasets; skipped RQ1/RQ2/RQ4 outcome/subset baselines.")


if __name__ == "__main__":
    main()
