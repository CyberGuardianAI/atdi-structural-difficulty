#!/usr/bin/env bash
set -euo pipefail

# Assumes data/full/swebench_verified/raw_tasks.csv exists and
# external/swebench-experiments has been cloned.

python - <<'PY'
import pandas as pd
x = pd.read_csv('data/full/swebench_verified/raw_tasks.csv')
pd.DataFrame({'instance_id': x['task_id'].str.replace('^swebench::', '', regex=True)}).to_csv('data/full/swebench_verified/instances.csv', index=False)
print('instances:', len(x))
PY

python experiments/04_convert_swebench_results.py \
  --instances-csv data/full/swebench_verified/instances.csv \
  --instance-col instance_id \
  --results-dir external/swebench-experiments/experiments/evaluation/verified \
  --out data/full/swebench_verified/raw_results.csv \
  --prefix swebench::

python experiments/06_run_outcome_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --out-dir results/swebench_outcome_baselines \
  --figures-dir figures/swebench_outcome_baselines

python experiments/07_run_subset_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --subset-sizes 16,32,64,128,256 \
  --random-repeats 500 \
  --out-dir results/swebench_subset_baselines \
  --figures-dir figures/swebench_subset_baselines
