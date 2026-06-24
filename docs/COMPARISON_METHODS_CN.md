# 对比方法说明

本文不是和 agent policy 比能力，而是和 **任务难度估计 / 子集选择 / 结构诊断 baseline** 比。

## RQ1/RQ2：失败率预测与特征重要性 baseline

命令：

```bash
python experiments/06_run_outcome_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --out-dir results/swebench_outcome_baselines \
  --figures-dir figures/swebench_outcome_baselines
```

包含以下 baseline：

| Baseline | 含义 |
|---|---|
| length_only | 只用任务描述 token 长度 |
| tool_count_only | 只用工具数量 |
| step_count_only | 只用估计步骤数 |
| metadata_only | 只用 benchmark/domain/family one-hot |
| text_tfidf | 只用任务文本 TF-IDF |
| unweighted_atdi | 所有结构特征等权 |
| structural_features_no_safety | 去掉安全相关特征 |
| structural_features_full | 全结构特征 supervised model |
| full_atdi | 你的 ATDI 指数 |

指标：

```text
Spearman / Kendall with failure_rate
Ridge CV R^2 / RMSE
RandomForest CV R^2
Logistic hard-task AUROC
RandomForest hard-task AUROC
```

## RQ4：子集选择 baseline

命令：

```bash
python experiments/07_run_subset_baselines.py \
  --data-dir data/full \
  --datasets swebench_verified \
  --subset-sizes 16,32,64,128,256 \
  --random-repeats 500 \
  --out-dir results/swebench_subset_baselines \
  --figures-dir figures/swebench_subset_baselines
```

包含以下 baseline：

| Method | 含义 |
|---|---|
| random | 普通随机抽样 |
| benchmark_balanced_random | 按 benchmark 分层随机 |
| difficulty_stratified_random | 按 ATDI bin 分层随机 |
| passrate_median | 选择 pass rate 最接近 0.5 的任务 |
| mid_range_30_70 | 选择 pass rate 在 30%-70% 的任务，接近近期低成本评测思路 |
| structure_kcenter | 结构特征空间 k-center/farthest-first |
| hybrid_structure_difficulty | 按 benchmark + difficulty 分层后做结构多样性选择，主方法 |
| official_subset | 可选，例如 WebArena-Verified Hard 258 |

指标：

```text
Spearman rank correlation
Kendall rank correlation
Top-k overlap
Score MAE
```

## 2021--2026 相关比较方法如何纳入

严格来说，2021--2026 年的 agent 方法多数是 **被评估对象** 或 **benchmark 来源**，不是本文方法的直接 baseline。本文直接 baseline 应该是：

1. 简单任务难度 proxy：length/tool/step；
2. 文本和 metadata proxy：TF-IDF/one-hot；
3. pass-rate subset selection：passrate_median / mid_range_30_70；
4. 官方 hard subset：WebArena-Verified Hard；
5. 结构覆盖方法：k-center / hybrid stratified.

如果论文中比较 GPT-4o、Claude、SeeAct、SWE-agent 等 agent，只能在有 `task_id,model,success` 的情况下把它们作为 leaderboard rows，而不是本文方法 baseline。
