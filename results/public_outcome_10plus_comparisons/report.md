# ATDI 10+ Baseline Comparison

## Run manifest

```json
{
  "datasets": [
    "swebench_verified",
    "agentdojo"
  ],
  "n_tasks_loaded": 1226,
  "n_feature_rows": 1226,
  "n_result_rows": 94578,
  "n_prediction_methods": 19,
  "n_subset_methods": 14,
  "subset_sizes": "16,32,64,128,256",
  "random_repeats": 500,
  "official_subset": null,
  "seed": 20260519
}
```

## RQ1/RQ2 prediction baselines

| method                       | method_family                 | uses_outcome_labels_for_selection_or_training   |   n_tasks |   spearman_with_failure |   kendall_with_failure |   hard_task_auc_oriented |      cv_r2 |    cv_rmse | notes                                                 |
|:-----------------------------|:------------------------------|:------------------------------------------------|----------:|------------------------:|-----------------------:|-------------------------:|-----------:|-----------:|:------------------------------------------------------|
| text_tfidf                   | supervised_text_predictor     | True                                            |      1226 |            nan          |           nan          |                 0.842607 |   0.451645 |   0.223636 | controls for textual/template artifacts               |
| structural_random_forest     | supervised_predictor          | True                                            |      1226 |            nan          |           nan          |                 0.795213 |   0.390427 |   0.235789 | supervised structural features with random forests    |
| structural_gradient_boosting | supervised_predictor          | True                                            |      1226 |            nan          |           nan          |                 0.77802  |   0.402151 |   0.233511 | supervised structural features with gradient boosting |
| structural_ridge             | supervised_predictor          | True                                            |      1226 |            nan          |           nan          |                 0.774099 |   0.371159 |   0.239487 | supervised structural features with linear models     |
| metadata_only                | supervised_metadata_predictor | True                                            |      1226 |            nan          |           nan          |                 0.752079 |   0.364172 |   0.240813 | controls for benchmark/domain/family bias             |
| safety_exposure_only         | scalar_proxy                  | False                                           |      1226 |              0.442011   |             0.333017   |                 0.71158  | nan        | nan        |                                                       |
| read_write_tool_ratio        | scalar_proxy                  | False                                           |      1226 |              0.350032   |             0.261052   |                 0.702783 | nan        | nan        |                                                       |
| unweighted_structural_index  | scalar_proxy                  | False                                           |      1226 |              0.213521   |             0.140392   |                 0.673383 | nan        | nan        |                                                       |
| memory_burden_only           | scalar_proxy                  | False                                           |      1226 |              0.286551   |             0.205876   |                 0.65531  | nan        | nan        |                                                       |
| full_atdi                    | scalar_proxy                  | False                                           |      1226 |              0.118959   |             0.0804014  |                 0.618925 | nan        | nan        |                                                       |
| atdi_without_safety          | scalar_proxy                  | False                                           |      1226 |              0.0625172  |             0.0445391  |                 0.59743  | nan        | nan        |                                                       |
| tool_count_only              | scalar_proxy                  | False                                           |      1226 |             -0.269405   |            -0.213333   |                 0.564554 | nan        | nan        |                                                       |
| constraint_count_only        | scalar_proxy                  | False                                           |      1226 |             -0.214457   |            -0.163892   |                 0.55191  | nan        | nan        |                                                       |
| step_count_only              | scalar_proxy                  | False                                           |      1226 |              0.0417486  |             0.0311827  |                 0.538597 | nan        | nan        |                                                       |
| dependency_depth_only        | scalar_proxy                  | False                                           |      1226 |              0.0461254  |             0.0363088  |                 0.533551 | nan        | nan        |                                                       |
| instruction_length_only      | scalar_proxy                  | False                                           |      1226 |             -0.0616142  |            -0.0312712  |                 0.527403 | nan        | nan        |                                                       |
| search_burden_only           | scalar_proxy                  | False                                           |      1226 |             -0.0353424  |            -0.0235417  |                 0.506188 | nan        | nan        |                                                       |
| branching_factor_only        | scalar_proxy                  | False                                           |      1226 |             -0.0783945  |            -0.0584728  |                 0.504477 | nan        | nan        |                                                       |
| random_score_control         | scalar_proxy                  | False                                           |      1226 |              0.00753299 |             0.00516132 |                 0.503033 | nan        | nan        |                                                       |

## RQ4 subset-selection baselines

| method                        |   subset_size |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |   n_repeats |
|:------------------------------|--------------:|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|------------:|
| atdi_median_difficulty        |            16 |             0.89492  |        nan          |            0.700497 |            0        |        0.117974  |           1 |
| atdi_top_easy                 |            16 |             0.868132 |        nan          |            0.709402 |            0.666667 |        0.115793  |           1 |
| atdi_top_hard                 |            16 |             0.849229 |        nan          |            0.676569 |            0        |        0.164589  |           1 |
| structure_kcenter             |            16 |             0.742343 |        nan          |            0.52     |            0        |        0.157156  |           1 |
| benchmark_difficulty_balanced |            16 |             0.725676 |          0.101127   |            0.523527 |            0.224    |        0.16022   |         500 |
| benchmark_balanced_random     |            16 |             0.71847  |          0.105726   |            0.516681 |            0.238    |        0.161266  |         500 |
| random                        |            16 |             0.713468 |          0.127902   |            0.513491 |            0.194667 |        0.165666  |         500 |
| difficulty_stratified_random  |            16 |             0.709966 |          0.11183    |            0.509243 |            0.205333 |        0.164677  |         500 |
| atdi_stratified               |            16 |             0.69852  |        nan          |            0.490889 |            0.666667 |        0.151882  |           1 |
| family_balanced_random        |            16 |             0.685835 |          0.0989079  |            0.493682 |            0.325333 |        0.178224  |         500 |
| mid_range_30_70               |            16 |             0.654644 |        nan          |            0.489906 |            0        |        0.215964  |           1 |
| outcome_entropy_oracle        |            16 |             0.654644 |        nan          |            0.489906 |            0        |        0.215964  |           1 |
| passrate_median               |            16 |             0.654644 |        nan          |            0.489906 |            0        |        0.215964  |           1 |
| hybrid_structure_difficulty   |            16 |             0.630427 |        nan          |            0.432764 |            0.333333 |        0.145317  |           1 |
| atdi_median_difficulty        |            32 |             0.935014 |        nan          |            0.776804 |            0        |        0.0980428 |           1 |
| atdi_top_easy                 |            32 |             0.909035 |        nan          |            0.760684 |            0.666667 |        0.0912554 |           1 |
| atdi_top_hard                 |            32 |             0.8967   |        nan          |            0.726711 |            0        |        0.125018  |           1 |
| structure_kcenter             |            32 |             0.840651 |        nan          |            0.646868 |            0        |        0.113635  |           1 |
| benchmark_balanced_random     |            32 |             0.827364 |          0.0627254  |            0.645909 |            0.406667 |        0.116138  |         500 |
| benchmark_difficulty_balanced |            32 |             0.819155 |          0.0673586  |            0.637217 |            0.392    |        0.120773  |         500 |
| family_balanced_random        |            32 |             0.817844 |          0.0525616  |            0.635421 |            0.449333 |        0.120816  |         500 |
| random                        |            32 |             0.817005 |          0.0775406  |            0.636428 |            0.399333 |        0.119928  |         500 |
| difficulty_stratified_random  |            32 |             0.816664 |          0.0664268  |            0.635303 |            0.388667 |        0.119876  |         500 |
| atdi_stratified               |            32 |             0.777008 |        nan          |            0.60593  |            0.666667 |        0.111217  |           1 |
| hybrid_structure_difficulty   |            32 |             0.747336 |        nan          |            0.539264 |            0        |        0.125581  |           1 |
| mid_range_30_70               |            32 |             0.658527 |        nan          |            0.487781 |            0        |        0.20582   |           1 |
| outcome_entropy_oracle        |            32 |             0.658527 |        nan          |            0.487781 |            0        |        0.20582   |           1 |
| passrate_median               |            32 |             0.658527 |        nan          |            0.487781 |            0        |        0.20582   |           1 |
| atdi_stratified               |            64 |             0.921131 |        nan          |            0.771784 |            0.333333 |        0.0641531 |           1 |
| atdi_top_hard                 |            64 |             0.918238 |        nan          |            0.770534 |            0        |        0.12201   |           1 |
| family_balanced_random        |            64 |             0.905564 |          0.0283102  |            0.748809 |            0.385333 |        0.0810237 |         500 |
| benchmark_difficulty_balanced |            64 |             0.899997 |          0.0380384  |            0.74411  |            0.404667 |        0.0815662 |         500 |
| random                        |            64 |             0.898066 |          0.0377169  |            0.741138 |            0.412    |        0.0830234 |         500 |
| benchmark_balanced_random     |            64 |             0.896258 |          0.0402329  |            0.740364 |            0.424667 |        0.0836988 |         500 |
| difficulty_stratified_random  |            64 |             0.895367 |          0.0391531  |            0.738128 |            0.424    |        0.0835742 |         500 |
| atdi_median_difficulty        |            64 |             0.880336 |        nan          |            0.731994 |            0.333333 |        0.0994462 |           1 |
| atdi_top_easy                 |            64 |             0.863689 |        nan          |            0.686713 |            0.666667 |        0.132332  |           1 |
| structure_kcenter             |            64 |             0.842532 |        nan          |            0.657006 |            0.666667 |        0.0972242 |           1 |
| hybrid_structure_difficulty   |            64 |             0.802361 |        nan          |            0.60067  |            0.333333 |        0.176363  |           1 |
| mid_range_30_70               |            64 |             0.733053 |        nan          |            0.571784 |            0.333333 |        0.194111  |           1 |
| outcome_entropy_oracle        |            64 |             0.733053 |        nan          |            0.571784 |            0.333333 |        0.194111  |           1 |
| passrate_median               |            64 |             0.733053 |        nan          |            0.571784 |            0.333333 |        0.194111  |           1 |
| atdi_stratified               |           128 |             0.952621 |        nan          |            0.815686 |            0.333333 |        0.0611075 |           1 |
| benchmark_difficulty_balanced |           128 |             0.949086 |          0.0178855  |            0.823541 |            0.476    |        0.0549148 |         500 |
| family_balanced_random        |           128 |             0.949013 |          0.017114   |            0.822907 |            0.486    |        0.0560513 |         500 |
| benchmark_balanced_random     |           128 |             0.947401 |          0.0210448  |            0.821272 |            0.48     |        0.054854  |         500 |
| difficulty_stratified_random  |           128 |             0.947247 |          0.0195806  |            0.82071  |            0.507333 |        0.0570605 |         500 |
| random                        |           128 |             0.946647 |          0.0205827  |            0.819896 |            0.488667 |        0.0562929 |         500 |
| atdi_top_hard                 |           128 |             0.93778  |        nan          |            0.820225 |            0        |        0.0938508 |           1 |
| structure_kcenter             |           128 |             0.913553 |        nan          |            0.744333 |            0.666667 |        0.0651085 |           1 |
| atdi_top_easy                 |           128 |             0.910664 |        nan          |            0.752918 |            0.666667 |        0.093564  |           1 |
| atdi_median_difficulty        |           128 |             0.906584 |        nan          |            0.788331 |            0.333333 |        0.0721565 |           1 |
| hybrid_structure_difficulty   |           128 |             0.900462 |        nan          |            0.720325 |            0.666667 |        0.078007  |           1 |
| mid_range_30_70               |           128 |             0.770439 |        nan          |            0.624199 |            0.333333 |        0.173663  |           1 |
| outcome_entropy_oracle        |           128 |             0.770439 |        nan          |            0.624199 |            0.333333 |        0.173663  |           1 |
| passrate_median               |           128 |             0.770439 |        nan          |            0.624199 |            0.333333 |        0.173663  |           1 |
| difficulty_stratified_random  |           256 |             0.976137 |          0.00774645 |            0.882023 |            0.599333 |        0.0367789 |         500 |
| benchmark_difficulty_balanced |           256 |             0.975872 |          0.00799902 |            0.881534 |            0.595333 |        0.0361774 |         500 |
| random                        |           256 |             0.975461 |          0.00834012 |            0.880454 |            0.582    |        0.0369451 |         500 |
| benchmark_balanced_random     |           256 |             0.97529  |          0.0088044  |            0.8803   |            0.608667 |        0.0370266 |         500 |
| family_balanced_random        |           256 |             0.974828 |          0.00886892 |            0.879505 |            0.603333 |        0.0369564 |         500 |
| atdi_stratified               |           256 |             0.969301 |        nan          |            0.859589 |            0.333333 |        0.0362464 |           1 |
| structure_kcenter             |           256 |             0.946071 |        nan          |            0.799617 |            1        |        0.0852045 |           1 |
| hybrid_structure_difficulty   |           256 |             0.94504  |        nan          |            0.805261 |            0.666667 |        0.0787177 |           1 |
| atdi_top_hard                 |           256 |             0.93595  |        nan          |            0.847648 |            0        |        0.0940078 |           1 |
| atdi_median_difficulty        |           256 |             0.90574  |        nan          |            0.797226 |            0.333333 |        0.068195  |           1 |
| mid_range_30_70               |           256 |             0.809004 |        nan          |            0.675466 |            0        |        0.152967  |           1 |
| outcome_entropy_oracle        |           256 |             0.809004 |        nan          |            0.675466 |            0        |        0.152967  |           1 |
| passrate_median               |           256 |             0.809004 |        nan          |            0.675466 |            0        |        0.152967  |           1 |
| atdi_top_easy                 |           256 |             0.506774 |        nan          |            0.306839 |            0        |        0.272824  |           1 |

## Method taxonomy

| method                        | comparison_class                        | role_or_origin                                                                                            |
|:------------------------------|:----------------------------------------|:----------------------------------------------------------------------------------------------------------|
| atdi_median_difficulty        | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| atdi_stratified               | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| atdi_top_easy                 | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| atdi_top_hard                 | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| atdi_without_safety           | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| benchmark_balanced_random     | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| benchmark_difficulty_balanced | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| branching_factor_only         | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| constraint_count_only         | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| dependency_depth_only         | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| difficulty_stratified_random  | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| family_balanced_random        | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| full_atdi                     | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| hybrid_structure_difficulty   | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
| instruction_length_only       | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| memory_burden_only            | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| metadata_only                 | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| mid_range_30_70               | recent_literature_or_benchmark_baseline | Recent outcome-aware benchmark reduction baseline: selects tasks with historical pass rate in [0.3, 0.7]. |
| outcome_entropy_oracle        | oracle_upper_bound                      | Oracle upper bound using outcome labels; not deployable without historical outcomes.                      |
| passrate_median               | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| random                        | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| random_score_control          | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| read_write_tool_ratio         | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| safety_exposure_only          | recent_literature_or_benchmark_baseline | Agent safety/tool-use exposure diagnostic axis inspired by recent tool-agent safety benchmarks.           |
| search_burden_only            | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| step_count_only               | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| structural_gradient_boosting  | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| structural_random_forest      | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| structural_ridge              | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| structure_kcenter             | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| text_tfidf                    | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| tool_count_only               | control_baseline                        | Classical/simple control baseline for experimental validity.                                              |
| unweighted_structural_index   | this_paper_or_ablation                  | ATDI method variant or ablation in this paper.                                                            |
