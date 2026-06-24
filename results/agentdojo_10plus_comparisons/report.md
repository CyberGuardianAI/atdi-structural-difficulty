# ATDI 10+ Baseline Comparison

## Run manifest

```json
{
  "datasets": [
    "agentdojo"
  ],
  "n_tasks_loaded": 726,
  "n_feature_rows": 726,
  "n_result_rows": 27578,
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
| text_tfidf                   | supervised_text_predictor     | True                                            |       726 |             nan         |            nan         |                 0.894721 |   0.645416 |   0.14193  | controls for textual/template artifacts               |
| structural_random_forest     | supervised_predictor          | True                                            |       726 |             nan         |            nan         |                 0.838063 |   0.547148 |   0.160396 | supervised structural features with random forests    |
| structural_ridge             | supervised_predictor          | True                                            |       726 |             nan         |            nan         |                 0.829566 |   0.495519 |   0.169292 | supervised structural features with linear models     |
| structural_gradient_boosting | supervised_predictor          | True                                            |       726 |             nan         |            nan         |                 0.820135 |   0.535696 |   0.162411 | supervised structural features with gradient boosting |
| read_write_tool_ratio        | scalar_proxy                  | False                                           |       726 |               0.489051  |              0.361538  |                 0.760764 | nan        | nan        |                                                       |
| safety_exposure_only         | scalar_proxy                  | False                                           |       726 |               0.463219  |              0.327554  |                 0.75991  | nan        | nan        |                                                       |
| unweighted_structural_index  | scalar_proxy                  | False                                           |       726 |               0.511413  |              0.359028  |                 0.753318 | nan        | nan        |                                                       |
| atdi_without_safety          | scalar_proxy                  | False                                           |       726 |               0.486411  |              0.339982  |                 0.727453 | nan        | nan        |                                                       |
| metadata_only                | supervised_metadata_predictor | True                                            |       726 |             nan         |            nan         |                 0.71933  |   0.463505 |   0.174581 | controls for benchmark/domain/family bias             |
| full_atdi                    | scalar_proxy                  | False                                           |       726 |               0.444831  |              0.309821  |                 0.711519 | nan        | nan        |                                                       |
| instruction_length_only      | scalar_proxy                  | False                                           |       726 |               0.474247  |              0.333099  |                 0.697067 | nan        | nan        |                                                       |
| memory_burden_only           | scalar_proxy                  | False                                           |       726 |               0.360323  |              0.261297  |                 0.659368 | nan        | nan        |                                                       |
| step_count_only              | scalar_proxy                  | False                                           |       726 |               0.287026  |              0.215004  |                 0.602791 | nan        | nan        |                                                       |
| dependency_depth_only        | scalar_proxy                  | False                                           |       726 |               0.222206  |              0.176135  |                 0.595418 | nan        | nan        |                                                       |
| search_burden_only           | scalar_proxy                  | False                                           |       726 |               0.159558  |              0.111622  |                 0.565222 | nan        | nan        |                                                       |
| branching_factor_only        | scalar_proxy                  | False                                           |       726 |               0.105263  |              0.0736556 |                 0.545361 | nan        | nan        |                                                       |
| tool_count_only              | scalar_proxy                  | False                                           |       726 |               0.0695356 |              0.0547648 |                 0.52941  | nan        | nan        |                                                       |
| constraint_count_only        | scalar_proxy                  | False                                           |       726 |               0.0949691 |              0.0784534 |                 0.519306 | nan        | nan        |                                                       |
| random_score_control         | scalar_proxy                  | False                                           |       726 |               0.017535  |              0.0110017 |                 0.518701 | nan        | nan        |                                                       |

## RQ4 subset-selection baselines

| method                        |   subset_size |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |   n_repeats |
|:------------------------------|--------------:|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|------------:|
| atdi_top_easy                 |            16 |             0.868132 |        nan          |            0.709402 |            0.666667 |        0.115793  |           1 |
| hybrid_structure_difficulty   |            16 |             0.85108  |        nan          |            0.661538 |            0.666667 |        0.10929   |           1 |
| structure_kcenter             |            16 |             0.84845  |        nan          |            0.654079 |            0.666667 |        0.109978  |           1 |
| atdi_stratified               |            16 |             0.68786  |        nan          |            0.523541 |            0.333333 |        0.132228  |           1 |
| family_balanced_random        |            16 |             0.683346 |          0.172141   |            0.530241 |            0.544    |        0.168663  |         500 |
| random                        |            16 |             0.682173 |          0.204429   |            0.534136 |            0.48     |        0.165302  |         500 |
| difficulty_stratified_random  |            16 |             0.680712 |          0.205948   |            0.530557 |            0.498667 |        0.165     |         500 |
| benchmark_balanced_random     |            16 |             0.676664 |          0.210096   |            0.529646 |            0.473333 |        0.161987  |         500 |
| benchmark_difficulty_balanced |            16 |             0.673511 |          0.215701   |            0.528288 |            0.483333 |        0.165417  |         500 |
| atdi_median_difficulty        |            16 |             0.657318 |        nan          |            0.485714 |            0.666667 |        0.22204   |           1 |
| mid_range_30_70               |            16 |             0.468323 |        nan          |            0.374741 |            0.666667 |        0.321636  |           1 |
| outcome_entropy_oracle        |            16 |             0.468323 |        nan          |            0.374741 |            0.666667 |        0.321636  |           1 |
| passrate_median               |            16 |             0.468323 |        nan          |            0.374741 |            0.666667 |        0.321636  |           1 |
| atdi_top_hard                 |            16 |             0.360254 |        nan          |            0.264271 |            0        |        0.172189  |           1 |
| hybrid_structure_difficulty   |            32 |             0.924916 |        nan          |            0.754527 |            0.666667 |        0.0794909 |           1 |
| atdi_top_easy                 |            32 |             0.894383 |        nan          |            0.720798 |            0.666667 |        0.0843881 |           1 |
| atdi_stratified               |            32 |             0.846714 |        nan          |            0.688531 |            0.666667 |        0.109385  |           1 |
| structure_kcenter             |            32 |             0.831321 |        nan          |            0.654728 |            0.333333 |        0.113558  |           1 |
| family_balanced_random        |            32 |             0.819599 |          0.0960031  |            0.662323 |            0.53     |        0.115239  |         500 |
| benchmark_difficulty_balanced |            32 |             0.804075 |          0.136388   |            0.651677 |            0.52     |        0.118309  |         500 |
| difficulty_stratified_random  |            32 |             0.803205 |          0.137999   |            0.651514 |            0.535333 |        0.117744  |         500 |
| random                        |            32 |             0.789816 |          0.166984   |            0.641231 |            0.528    |        0.119813  |         500 |
| benchmark_balanced_random     |            32 |             0.785499 |          0.165292   |            0.638011 |            0.522    |        0.118868  |         500 |
| atdi_top_hard                 |            32 |             0.653277 |        nan          |            0.479915 |            0        |        0.136431  |           1 |
| atdi_median_difficulty        |            32 |             0.622099 |        nan          |            0.50503  |            1        |        0.154149  |           1 |
| mid_range_30_70               |            32 |             0.543997 |        nan          |            0.41167  |            0.333333 |        0.267594  |           1 |
| outcome_entropy_oracle        |            32 |             0.543997 |        nan          |            0.41167  |            0.333333 |        0.267594  |           1 |
| passrate_median               |            32 |             0.543997 |        nan          |            0.41167  |            0.333333 |        0.267594  |           1 |
| structure_kcenter             |            64 |             0.922099 |        nan          |            0.764185 |            1        |        0.0713483 |           1 |
| benchmark_difficulty_balanced |            64 |             0.905527 |          0.0504793  |            0.763961 |            0.584    |        0.0793802 |         500 |
| family_balanced_random        |            64 |             0.903553 |          0.0467684  |            0.761518 |            0.576667 |        0.0784302 |         500 |
| difficulty_stratified_random  |            64 |             0.900322 |          0.0805105  |            0.761391 |            0.600667 |        0.0785003 |         500 |
| random                        |            64 |             0.898638 |          0.0561755  |            0.757486 |            0.604    |        0.079308  |         500 |
| benchmark_balanced_random     |            64 |             0.897675 |          0.0583725  |            0.757225 |            0.598667 |        0.0792804 |         500 |
| atdi_stratified               |            64 |             0.896982 |        nan          |            0.746479 |            0.333333 |        0.0814503 |           1 |
| atdi_top_easy                 |            64 |             0.85513  |        nan          |            0.677389 |            0.333333 |        0.131294  |           1 |
| atdi_top_hard                 |            64 |             0.844961 |        nan          |            0.623679 |            0        |        0.140997  |           1 |
| hybrid_structure_difficulty   |            64 |             0.752046 |        nan          |            0.620926 |            0.666667 |        0.103515  |           1 |
| atdi_median_difficulty        |            64 |             0.645641 |        nan          |            0.532394 |            1        |        0.134839  |           1 |
| mid_range_30_70               |            64 |             0.603622 |        nan          |            0.452716 |            0.333333 |        0.227108  |           1 |
| outcome_entropy_oracle        |            64 |             0.603622 |        nan          |            0.452716 |            0.333333 |        0.227108  |           1 |
| passrate_median               |            64 |             0.603622 |        nan          |            0.452716 |            0.333333 |        0.227108  |           1 |
| hybrid_structure_difficulty   |           128 |             0.956841 |        nan          |            0.827767 |            0.666667 |        0.06448   |           1 |
| family_balanced_random        |           128 |             0.9552   |          0.019156   |            0.843166 |            0.717333 |        0.0516634 |         500 |
| random                        |           128 |             0.954228 |          0.0222599  |            0.841619 |            0.708    |        0.0530003 |         500 |
| difficulty_stratified_random  |           128 |             0.954132 |          0.0231933  |            0.842342 |            0.710667 |        0.0519914 |         500 |
| benchmark_balanced_random     |           128 |             0.953481 |          0.0228255  |            0.841434 |            0.706    |        0.0519225 |         500 |
| benchmark_difficulty_balanced |           128 |             0.951861 |          0.0261533  |            0.838932 |            0.724667 |        0.0521095 |         500 |
| structure_kcenter             |           128 |             0.951207 |        nan          |            0.8334   |            1        |        0.0562976 |           1 |
| atdi_top_easy                 |           128 |             0.943897 |        nan          |            0.805231 |            0.666667 |        0.0789793 |           1 |
| atdi_stratified               |           128 |             0.921697 |        nan          |            0.822133 |            1        |        0.049283  |           1 |
| atdi_top_hard                 |           128 |             0.726813 |        nan          |            0.592547 |            0.666667 |        0.154444  |           1 |
| outcome_entropy_oracle        |           128 |             0.66167  |        nan          |            0.503421 |            0        |        0.197688  |           1 |
| atdi_median_difficulty        |           128 |             0.659524 |        nan          |            0.558149 |            1        |        0.116328  |           1 |
| mid_range_30_70               |           128 |             0.65674  |        nan          |            0.501811 |            0        |        0.196032  |           1 |
| passrate_median               |           128 |             0.65674  |        nan          |            0.501811 |            0        |        0.196032  |           1 |
| family_balanced_random        |           256 |             0.980285 |          0.00821621 |            0.902281 |            0.805333 |        0.0313572 |         500 |
| benchmark_balanced_random     |           256 |             0.980113 |          0.00863998 |            0.901798 |            0.818    |        0.0320365 |         500 |
| difficulty_stratified_random  |           256 |             0.979801 |          0.00843154 |            0.901146 |            0.804667 |        0.031958  |         500 |
| benchmark_difficulty_balanced |           256 |             0.979681 |          0.0095692  |            0.901167 |            0.794667 |        0.0317561 |         500 |
| random                        |           256 |             0.979573 |          0.00936217 |            0.900753 |            0.810667 |        0.0320757 |         500 |
| atdi_top_easy                 |           256 |             0.975352 |        nan          |            0.88169  |            0.666667 |        0.0514241 |           1 |
| hybrid_structure_difficulty   |           256 |             0.972032 |        nan          |            0.868813 |            0.666667 |        0.0442792 |           1 |
| structure_kcenter             |           256 |             0.972032 |        nan          |            0.868813 |            0.666667 |        0.0442792 |           1 |
| atdi_stratified               |           256 |             0.951341 |        nan          |            0.845473 |            1        |        0.0397269 |           1 |
| atdi_median_difficulty        |           256 |             0.898592 |        nan          |            0.781087 |            1        |        0.0597502 |           1 |
| mid_range_30_70               |           256 |             0.775654 |        nan          |            0.615292 |            0.333333 |        0.151154  |           1 |
| outcome_entropy_oracle        |           256 |             0.775654 |        nan          |            0.615292 |            0.333333 |        0.151154  |           1 |
| passrate_median               |           256 |             0.775654 |        nan          |            0.615292 |            0.333333 |        0.151154  |           1 |
| atdi_top_hard                 |           256 |             0.637257 |        nan          |            0.511469 |            0.666667 |        0.155725  |           1 |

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
