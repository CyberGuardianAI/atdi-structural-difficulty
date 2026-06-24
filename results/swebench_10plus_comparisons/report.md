# ATDI 10+ Baseline Comparison

## Run manifest

```json
{
  "datasets": [
    "swebench_verified"
  ],
  "n_tasks_loaded": 500,
  "n_feature_rows": 500,
  "n_result_rows": 67000,
  "n_prediction_methods": 19,
  "n_subset_methods": 14,
  "subset_sizes": "16,32,64,128,256",
  "random_repeats": 500,
  "official_subset": null,
  "seed": 20260519
}
```

## RQ1/RQ2 prediction baselines

| method                       | method_family                 | uses_outcome_labels_for_selection_or_training   |   n_tasks |   spearman_with_failure |   kendall_with_failure |   hard_task_auc_oriented |       cv_r2 |    cv_rmse | notes                                                 |
|:-----------------------------|:------------------------------|:------------------------------------------------|----------:|------------------------:|-----------------------:|-------------------------:|------------:|-----------:|:------------------------------------------------------|
| structural_ridge             | supervised_predictor          | True                                            |       500 |             nan         |            nan         |                 0.695848 |   0.117378  |   0.29764  | supervised structural features with linear models     |
| structural_random_forest     | supervised_predictor          | True                                            |       500 |             nan         |            nan         |                 0.681862 |   0.0146434 |   0.314485 | supervised structural features with random forests    |
| structural_gradient_boosting | supervised_predictor          | True                                            |       500 |             nan         |            nan         |                 0.668985 |  -0.037941  |   0.322768 | supervised structural features with gradient boosting |
| step_count_only              | scalar_proxy                  | False                                           |       500 |               0.296579  |              0.211223  |                 0.662008 | nan         | nan        |                                                       |
| search_burden_only           | scalar_proxy                  | False                                           |       500 |               0.296579  |              0.211223  |                 0.662008 | nan         | nan        |                                                       |
| instruction_length_only      | scalar_proxy                  | False                                           |       500 |               0.237229  |              0.159974  |                 0.643812 | nan         | nan        |                                                       |
| full_atdi                    | scalar_proxy                  | False                                           |       500 |               0.245098  |              0.164823  |                 0.640033 | nan         | nan        |                                                       |
| dependency_depth_only        | scalar_proxy                  | False                                           |       500 |               0.2541    |              0.187728  |                 0.635273 | nan         | nan        |                                                       |
| unweighted_structural_index  | scalar_proxy                  | False                                           |       500 |               0.233247  |              0.156464  |                 0.631146 | nan         | nan        |                                                       |
| atdi_without_safety          | scalar_proxy                  | False                                           |       500 |               0.233247  |              0.156464  |                 0.631146 | nan         | nan        |                                                       |
| memory_burden_only           | scalar_proxy                  | False                                           |       500 |               0.216601  |              0.155117  |                 0.627662 | nan         | nan        |                                                       |
| text_tfidf                   | supervised_text_predictor     | True                                            |       500 |             nan         |            nan         |                 0.586604 |   0.0231395 |   0.313127 | controls for textual/template artifacts               |
| metadata_only                | supervised_metadata_predictor | True                                            |       500 |             nan         |            nan         |                 0.57361  |   0.017826  |   0.313977 | controls for benchmark/domain/family bias             |
| constraint_count_only        | scalar_proxy                  | False                                           |       500 |               0.0814709 |              0.0585192 |                 0.568016 | nan         | nan        |                                                       |
| random_score_control         | scalar_proxy                  | False                                           |       500 |               0.0583406 |              0.0398077 |                 0.533027 | nan         | nan        |                                                       |
| safety_exposure_only         | scalar_proxy                  | False                                           |       500 |             nan         |            nan         |                 0.5      | nan         | nan        |                                                       |
| tool_count_only              | scalar_proxy                  | False                                           |       500 |             nan         |            nan         |               nan        | nan         | nan        |                                                       |
| read_write_tool_ratio        | scalar_proxy                  | False                                           |       500 |             nan         |            nan         |               nan        | nan         | nan        |                                                       |
| branching_factor_only        | scalar_proxy                  | False                                           |       500 |             nan         |            nan         |               nan        | nan         | nan        |                                                       |

## RQ4 subset-selection baselines

| method                        |   subset_size |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |   n_repeats |
|:------------------------------|--------------:|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|------------:|
| outcome_entropy_oracle        |            16 |             0.942358 |       nan           |            0.774436 |            0        |        0.148642  |           1 |
| mid_range_30_70               |            16 |             0.93968  |       nan           |            0.767927 |            0        |        0.147813  |           1 |
| passrate_median               |            16 |             0.93968  |       nan           |            0.767927 |            0        |        0.147813  |           1 |
| atdi_median_difficulty        |            16 |             0.932667 |       nan           |            0.768601 |            0.666667 |        0.100683  |           1 |
| hybrid_structure_difficulty   |            16 |             0.914313 |       nan           |            0.733588 |            0        |        0.11234   |           1 |
| atdi_stratified               |            16 |             0.905116 |       nan           |            0.721692 |            0.333333 |        0.122325  |           1 |
| benchmark_balanced_random     |            16 |             0.890938 |         0.039439    |            0.70712  |            0.152    |        0.0900244 |         500 |
| benchmark_difficulty_balanced |            16 |             0.890269 |         0.039324    |            0.706187 |            0.152667 |        0.0901099 |         500 |
| random                        |            16 |             0.888912 |         0.0444651   |            0.704728 |            0.166    |        0.0900062 |         500 |
| difficulty_stratified_random  |            16 |             0.888884 |         0.0416851   |            0.70501  |            0.176    |        0.0889616 |         500 |
| atdi_top_hard                 |            16 |             0.888642 |       nan           |            0.697004 |            0        |        0.154377  |           1 |
| family_balanced_random        |            16 |             0.888622 |         0.0407126   |            0.703955 |            0.153333 |        0.0888442 |         500 |
| atdi_top_easy                 |            16 |             0.843534 |       nan           |            0.650769 |            0        |        0.133388  |           1 |
| structure_kcenter             |            16 |             0.806586 |       nan           |            0.609696 |            0        |        0.0858321 |           1 |
| mid_range_30_70               |            32 |             0.96765  |       nan           |            0.836382 |            0        |        0.153425  |           1 |
| outcome_entropy_oracle        |            32 |             0.96765  |       nan           |            0.836382 |            0        |        0.153425  |           1 |
| passrate_median               |            32 |             0.96765  |       nan           |            0.836382 |            0        |        0.153425  |           1 |
| atdi_stratified               |            32 |             0.963102 |       nan           |            0.840646 |            0.666667 |        0.0582612 |           1 |
| atdi_median_difficulty        |            32 |             0.954428 |       nan           |            0.818427 |            0.666667 |        0.0461101 |           1 |
| hybrid_structure_difficulty   |            32 |             0.95168  |       nan           |            0.81304  |            0.333333 |        0.0555336 |           1 |
| benchmark_difficulty_balanced |            32 |             0.948683 |         0.0134064   |            0.804283 |            0.258667 |        0.0613417 |         500 |
| benchmark_balanced_random     |            32 |             0.948497 |         0.0142071   |            0.80395  |            0.275333 |        0.0615882 |         500 |
| random                        |            32 |             0.947742 |         0.014838    |            0.802623 |            0.269333 |        0.0619977 |         500 |
| difficulty_stratified_random  |            32 |             0.947687 |         0.015262    |            0.802643 |            0.284    |        0.062191  |         500 |
| family_balanced_random        |            32 |             0.946452 |         0.0158029   |            0.800677 |            0.268667 |        0.0630345 |         500 |
| atdi_top_hard                 |            32 |             0.938982 |       nan           |            0.782965 |            0        |        0.120369  |           1 |
| atdi_top_easy                 |            32 |             0.919021 |       nan           |            0.75693  |            0.333333 |        0.122209  |           1 |
| structure_kcenter             |            32 |             0.90163  |       nan           |            0.725732 |            0        |        0.0723657 |           1 |
| hybrid_structure_difficulty   |            64 |             0.984838 |       nan           |            0.895635 |            0.333333 |        0.0314552 |           1 |
| mid_range_30_70               |            64 |             0.982553 |       nan           |            0.882168 |            0        |        0.145535  |           1 |
| outcome_entropy_oracle        |            64 |             0.982553 |       nan           |            0.882168 |            0        |        0.145535  |           1 |
| passrate_median               |            64 |             0.982553 |       nan           |            0.882168 |            0        |        0.145535  |           1 |
| atdi_median_difficulty        |            64 |             0.977177 |       nan           |            0.873415 |            0.333333 |        0.029584  |           1 |
| atdi_stratified               |            64 |             0.976279 |       nan           |            0.870273 |            0        |        0.031541  |           1 |
| random                        |            64 |             0.976094 |         0.00530428  |            0.869904 |            0.424    |        0.0421503 |         500 |
| family_balanced_random        |            64 |             0.976006 |         0.00555034  |            0.869928 |            0.392    |        0.0431173 |         500 |
| benchmark_balanced_random     |            64 |             0.975912 |         0.00487217  |            0.869405 |            0.431333 |        0.0422835 |         500 |
| difficulty_stratified_random  |            64 |             0.975604 |         0.00553619  |            0.868901 |            0.404    |        0.0417279 |         500 |
| benchmark_difficulty_balanced |            64 |             0.975589 |         0.00524408  |            0.868814 |            0.4      |        0.0423645 |         500 |
| atdi_top_hard                 |            64 |             0.972249 |       nan           |            0.85748  |            0.666667 |        0.0920942 |           1 |
| structure_kcenter             |            64 |             0.962254 |       nan           |            0.837055 |            0        |        0.0745616 |           1 |
| atdi_top_easy                 |            64 |             0.955571 |       nan           |            0.822691 |            0        |        0.144057  |           1 |
| atdi_stratified               |           128 |             0.991686 |       nan           |            0.925485 |            0.666667 |        0.0185597 |           1 |
| mid_range_30_70               |           128 |             0.990888 |       nan           |            0.919874 |            0.333333 |        0.127635  |           1 |
| outcome_entropy_oracle        |           128 |             0.990888 |       nan           |            0.919874 |            0.333333 |        0.127635  |           1 |
| passrate_median               |           128 |             0.990888 |       nan           |            0.919874 |            0.333333 |        0.127635  |           1 |
| atdi_top_hard                 |           128 |             0.990778 |       nan           |            0.921894 |            1        |        0.0733535 |           1 |
| hybrid_structure_difficulty   |           128 |             0.989661 |       nan           |            0.918303 |            0.333333 |        0.020056  |           1 |
| family_balanced_random        |           128 |             0.989412 |         0.00200455  |            0.916371 |            0.558667 |        0.0274392 |         500 |
| atdi_median_difficulty        |           128 |             0.989371 |       nan           |            0.914488 |            0.666667 |        0.0202607 |           1 |
| benchmark_balanced_random     |           128 |             0.989349 |         0.00186599  |            0.916086 |            0.578667 |        0.0282599 |         500 |
| benchmark_difficulty_balanced |           128 |             0.989303 |         0.00200162  |            0.9159   |            0.572667 |        0.028397  |         500 |
| random                        |           128 |             0.989222 |         0.00194496  |            0.915733 |            0.577333 |        0.0267762 |         500 |
| difficulty_stratified_random  |           128 |             0.989146 |         0.00227261  |            0.915434 |            0.559333 |        0.0273802 |         500 |
| structure_kcenter             |           128 |             0.986928 |       nan           |            0.905959 |            0.666667 |        0.0394025 |           1 |
| atdi_top_easy                 |           128 |             0.98402  |       nan           |            0.895635 |            0        |        0.120561  |           1 |
| mid_range_30_70               |           256 |             0.997446 |       nan           |            0.964987 |            0.666667 |        0.0841936 |           1 |
| outcome_entropy_oracle        |           256 |             0.997446 |       nan           |            0.964987 |            0.666667 |        0.0841936 |           1 |
| passrate_median               |           256 |             0.997446 |       nan           |            0.964987 |            0.666667 |        0.0841936 |           1 |
| atdi_top_hard                 |           256 |             0.996793 |       nan           |            0.957356 |            1        |        0.0711978 |           1 |
| benchmark_difficulty_balanced |           256 |             0.996077 |         0.00068239  |            0.952381 |            0.761333 |        0.0156481 |         500 |
| difficulty_stratified_random  |           256 |             0.996023 |         0.000741188 |            0.952176 |            0.784    |        0.0156549 |         500 |
| random                        |           256 |             0.995997 |         0.00070789  |            0.951913 |            0.792    |        0.0160673 |         500 |
| benchmark_balanced_random     |           256 |             0.995992 |         0.00073633  |            0.951984 |            0.79     |        0.0155135 |         500 |
| family_balanced_random        |           256 |             0.995977 |         0.000737078 |            0.951769 |            0.79     |        0.0156096 |         500 |
| atdi_stratified               |           256 |             0.995756 |       nan           |            0.94995  |            1        |        0.0125434 |           1 |
| atdi_median_difficulty        |           256 |             0.995192 |       nan           |            0.947705 |            0.666667 |        0.0150028 |           1 |
| hybrid_structure_difficulty   |           256 |             0.994943 |       nan           |            0.945461 |            0.666667 |        0.0285166 |           1 |
| structure_kcenter             |           256 |             0.994943 |       nan           |            0.945461 |            0.666667 |        0.0285166 |           1 |
| atdi_top_easy                 |           256 |             0.994544 |       nan           |            0.944563 |            0.666667 |        0.0668633 |           1 |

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
