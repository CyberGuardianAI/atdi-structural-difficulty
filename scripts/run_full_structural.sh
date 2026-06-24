#!/usr/bin/env bash
set -euo pipefail

DATASETS="webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob"

python experiments/01_prepare_full_datasets.py \
  --datasets "$DATASETS" \
  --out-dir data/full \
  --extract-webarena-hard \
  --continue-on-error

python experiments/02_audit_full_coverage.py \
  --data-dir data/full \
  --datasets "$DATASETS" \
  --out-dir results/full_audit

python experiments/03_run_tasks_only_diagnostics.py \
  --data-dir data/full \
  --datasets "$DATASETS" \
  --out-dir results/full_tasks_only \
  --figures-dir figures/full_tasks_only
