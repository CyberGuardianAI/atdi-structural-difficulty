#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob}"
OUTCOME_DATASETS="${OUTCOME_DATASETS:-swebench_verified}"
SUBSET_SIZES="${SUBSET_SIZES:-16,32,64,128,256}"
RANDOM_REPEATS="${RANDOM_REPEATS:-500}"

python experiments/00_smoke_test.py

python experiments/01_prepare_full_datasets.py \
  --datasets "$DATASETS" \
  --out-dir data/full \
  --extract-webarena-hard \
  --agentdojo-security-mode cross_product

python experiments/02_audit_full_coverage.py \
  --data-dir data/full \
  --datasets "$DATASETS" \
  --out-dir results/full_audit

python experiments/03_run_tasks_only_diagnostics.py \
  --data-dir data/full \
  --datasets "$DATASETS" \
  --out-dir results/full_tasks_only \
  --figures-dir figures/full_tasks_only

# Outcome baselines require data/full/<dataset>/raw_results.csv.
python experiments/06_run_outcome_baselines.py \
  --data-dir data/full \
  --datasets "$OUTCOME_DATASETS" \
  --out-dir results/outcome_baselines \
  --figures-dir figures/outcome_baselines

python experiments/07_run_subset_baselines.py \
  --data-dir data/full \
  --datasets "$OUTCOME_DATASETS" \
  --subset-sizes "$SUBSET_SIZES" \
  --random-repeats "$RANDOM_REPEATS" \
  --out-dir results/subset_baselines \
  --figures-dir figures/subset_baselines

python experiments/09_run_10plus_comparison_baselines.py \
  --data-dir data/full \
  --datasets "$OUTCOME_DATASETS" \
  --subset-sizes "$SUBSET_SIZES" \
  --random-repeats "$RANDOM_REPEATS" \
  --out-dir results/tenplus_comparisons \
  --figures-dir figures/tenplus_comparisons \
  --mode both
