# ATDI Full Benchmark Suite

这是用于论文 **Model-Free Difficulty Diagnostics for LLM-Agent Benchmarks** 的完整本地代码包。

核心目标不是运行 LLM agent，而是：

1. 从真实 agent benchmark 中全量抽取任务结构元数据；
2. 计算 ATDI（Agent Task Difficulty Index）和结构特征；
3. 做 benchmark 难度分布、覆盖、聚类、冗余诊断；
4. 在有真实逐任务结果的 benchmark 上，比较 ATDI 与其他 baselines；
5. 做结构感知子集选择与 leaderboard fidelity 对比。

## 快速安装

```bash
unzip atdi_full_benchmark_suite.zip
cd atdi_full_benchmark_suite
python -m venv .venv
source .venv/bin/activate
pip install -U pip wheel setuptools
pip install -e .
pip install -r requirements_real.txt
```

按需安装真实 benchmark 包：

```bash
pip install datasets huggingface_hub
pip install webarena-verified browsergym-webarena-verified
pip install browsergym-workarena
pip install browsergym-miniwob miniwob gymnasium
pip install agentdojo
pip install swebench
```

## 一键跑全量结构数据

```bash
python experiments/01_prepare_full_datasets.py \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir data/full \
  --extract-webarena-hard \
  --continue-on-error
```

如果某些 package 自动找不到，显式传路径：

```bash
python experiments/01_prepare_full_datasets.py \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir data/full \
  --webarena-json external/webarena-verified.json \
  --workarena-path /path/to/browsergym/workarena \
  --agentdojo-path /path/to/agentdojo/src/agentdojo \
  --agentdojo-security-mode cross_product \
  --extract-webarena-hard
```

## 覆盖度审计

```bash
python experiments/02_audit_full_coverage.py \
  --data-dir data/full \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir results/full_audit
```

输出：

```text
results/full_audit/coverage_audit.csv
results/full_audit/data_manifest.json
```

## 跑 RQ3/RQ5：全量任务结构诊断

```bash
python experiments/03_run_tasks_only_diagnostics.py \
  --data-dir data/full \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir results/full_tasks_only \
  --figures-dir figures/full_tasks_only
```

输出：

```text
results/full_tasks_only/features.csv
results/full_tasks_only/coverage.csv
results/full_tasks_only/feature_profile.csv
results/full_tasks_only/clusters_redundancy.csv
figures/full_tasks_only/difficulty_distribution.png
figures/full_tasks_only/atdi_boxplot.png
```

## 接入 SWE-bench 多模型公开结果

```bash
mkdir -p external
git clone https://github.com/SWE-bench/experiments external/swebench-experiments

python - <<'PY'
import pandas as pd
x = pd.read_csv('data/full/swebench_verified/raw_tasks.csv')
pd.DataFrame({'instance_id': x['task_id'].str.replace('^swebench::', '', regex=True)}).to_csv('data/full/swebench_verified/instances.csv', index=False)
PY

python experiments/04_convert_swebench_results.py \
  --instances-csv data/full/swebench_verified/instances.csv \
  --instance-col instance_id \
  --results-dir external/swebench-experiments/experiments/evaluation/verified \
  --out data/full/swebench_verified/raw_results.csv \
  --prefix swebench::
```

## 跑 RQ1/RQ2：失败率预测 baseline 对比

```bash
python experiments/06_run_outcome_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --out-dir results/swebench_outcome_baselines \
  --figures-dir figures/swebench_outcome_baselines
```

比较方法包括：

```text
length_only
tool_count_only
step_count_only
metadata_only
text_tfidf
unweighted_atdi
structural_features_no_safety
structural_features_full
full_atdi
```

## 跑 RQ4：子集选择 baseline 对比

```bash
python experiments/07_run_subset_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --subset-sizes 16,32,64,128,256 \
  --random-repeats 500 \
  --out-dir results/swebench_subset_baselines \
  --figures-dir figures/swebench_subset_baselines
```

比较方法包括：

```text
random
benchmark_balanced_random
difficulty_stratified_random
passrate_median
mid_range_30_70
structure_kcenter
hybrid_structure_difficulty
official_subset（可选，例如 WebArena-Verified Hard）
```

## 一键跑 pipeline

当你已经准备好 `raw_results.csv`，例如 SWE-bench Verified：

```bash
python experiments/08_run_full_pipeline.py \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --data-dir data/full \
  --outcome-datasets swebench_verified \
  --subset-sizes 16,32,64,128,256 \
  --random-repeats 500 \
  --skip-extract
```

去掉 `--skip-extract` 就会从头抽取数据。

## 先跑 smoke test

```bash
python experiments/00_smoke_test.py
```

这个命令不需要任何真实 benchmark，用于确认安装和代码接口没有问题。

## v2 更新：10+ 对比方法

本版本新增：

```text
experiments/09_run_10plus_comparison_baselines.py
scripts/run_final_full_experiment.sh
docs/FINAL_FULL_RUNBOOK_CN.md
```

`09_run_10plus_comparison_baselines.py` 会在有真实 `raw_results.csv` 的数据集上运行 10+ prediction baselines 和 10+ subset-selection baselines。
