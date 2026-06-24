# ATDI 最终全量实验运行说明

这份 v2 代码包把全量结构抽取、覆盖度审计、tasks-only 诊断、真实 outcome baseline、RQ4 子集选择，以及 10+ 对比方法整合到一个项目中。

## 关键原则

1. `01_prepare_full_datasets.py` 跑的是 benchmark task metadata / task config 的全量结构抽取。
2. RQ1/RQ2/RQ4 需要 `raw_results.csv`，即 `task_id,model,success` 逐任务模型结果。
3. 如果一个 benchmark 没有 `raw_results.csv`，它只能参与 RQ3/RQ5，不能参与真实 RQ1/RQ2/RQ4。
4. 最终论文不要把 proxy 或缺标签结果写成真实 leaderboard fidelity。

## 最终运行顺序

```bash
python experiments/00_smoke_test.py

python experiments/01_prepare_full_datasets.py \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir data/full \
  --extract-webarena-hard \
  --agentdojo-security-mode cross_product

python experiments/02_audit_full_coverage.py \
  --data-dir data/full \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir results/full_audit

python experiments/03_run_tasks_only_diagnostics.py \
  --data-dir data/full \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir results/full_tasks_only \
  --figures-dir figures/full_tasks_only
```

## SWE-bench Verified 结果接入

```bash
mkdir -p external
git clone https://github.com/SWE-bench/experiments external/swebench-experiments

python - <<'PY'
import pandas as pd
x = pd.read_csv("data/full/swebench_verified/raw_tasks.csv")
pd.DataFrame({
    "instance_id": x["task_id"].str.replace("^swebench::", "", regex=True)
}).to_csv("data/full/swebench_verified/instances.csv", index=False)
print("instances:", len(x))
PY

python experiments/04_convert_swebench_results.py \
  --instances-csv data/full/swebench_verified/instances.csv \
  --instance-col instance_id \
  --results-dir external/swebench-experiments/experiments/evaluation/verified \
  --out data/full/swebench_verified/raw_results.csv \
  --prefix swebench::
```

## 10+ 对比方法

```bash
python experiments/09_run_10plus_comparison_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --subset-sizes 16,32,64,128,256 \
  --random-repeats 500 \
  --out-dir results/swebench_10plus_comparisons \
  --figures-dir figures/swebench_10plus_comparisons \
  --mode both
```

输出：

```text
results/swebench_10plus_comparisons/rq1_rq2_10plus_prediction_baselines.csv
results/swebench_10plus_comparisons/rq4_10plus_subset_baselines_summary.csv
results/swebench_10plus_comparisons/baseline_method_taxonomy.csv
results/swebench_10plus_comparisons/report.md
figures/swebench_10plus_comparisons/*.png
```

## 最终检查

```bash
cat results/full_audit/coverage_audit.csv
cat results/swebench_10plus_comparisons/run_manifest.json
```

如果 `raw_results.csv` 不存在，`06/07/09` 会失败，这是正确行为；说明你还没有真实逐任务结果。
