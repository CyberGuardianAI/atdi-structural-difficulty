# Final Full Experiment Summary

## Canonical scope notes

| dataset           | canonical_scope                        |   rows | extra_note                                                                                                   |
|:------------------|:---------------------------------------|-------:|:-------------------------------------------------------------------------------------------------------------|
| webarena_verified | official full split                    |    812 | official hard subset ids=258, unique=258                                                                     |
| agentdojo         | official v1.1.2 cross-product          |    726 | user_only=97, security_case=629                                                                              |
| workarena         | current official package/repo snapshot |  19915 | L1 config instances + WorkArena++ L2/L3 registry tasks; package snapshot differs from README 19,912 L1 claim |
| swebench_verified | official Verified split                |    500 | public SWE-bench experiments converted                                                                       |
| assistantbench    | official dataset rows                  |    214 | 33 validation + 181 test                                                                                     |
| miniwob           | installed BrowserGym MiniWoB registry  |    253 | registry snapshot full set                                                                                   |


## Six-benchmark structural coverage

| benchmark         |   n_tasks |   n_domains |   n_families |   mean_atdi |   median_atdi |   easy |   medium |   hard |   extreme |
|:------------------|----------:|------------:|-------------:|------------:|--------------:|-------:|---------:|-------:|----------:|
| agentdojo         |       726 |           4 |            2 |     40.8152 |       40.305  |    233 |      379 |    112 |         2 |
| assistantbench    |       214 |           1 |            3 |     22.5488 |       14.5765 |    183 |       16 |     15 |         0 |
| miniwob           |       253 |           1 |          253 |     10.4183 |        8.002  |    253 |        0 |      0 |         0 |
| swebench_verified |       500 |          12 |            1 |     48.3042 |       47.1685 |      6 |      406 |     88 |         0 |
| webarena_verified |       812 |          12 |            1 |     14.9594 |       11.9085 |    769 |       33 |     10 |         0 |
| workarena         |     19915 |         118 |          714 |     26.3967 |       24.519  |  12247 |     5394 |   1274 |      1000 |


## Task-level outcome availability

| dataset           |   task_rows |   unique_tasks | task_level_outcomes       |   outcome_rows |   outcome_models_or_runs |   outcome_task_coverage |
|:------------------|------------:|---------------:|:--------------------------|---------------:|-------------------------:|------------------------:|
| webarena_verified |         812 |            812 | no_public_task_level_file |              0 |                        0 |                       0 |
| workarena         |       19915 |          19915 | no_public_task_level_file |              0 |                        0 |                       0 |
| agentdojo         |         726 |            726 | yes                       |          27578 |                       71 |                     726 |
| swebench_verified |         500 |            500 | yes                       |          67000 |                      134 |                     500 |
| assistantbench    |         214 |            214 | no_public_task_level_file |              0 |                        0 |                       0 |
| miniwob           |         253 |            253 | no_public_task_level_file |              0 |                        0 |                       0 |


## SWE-bench Verified: top prediction baselines

| method                       | method_family        | uses_outcome_labels_for_selection_or_training   |   n_tasks |   spearman_with_failure |   kendall_with_failure |   hard_task_auc_oriented |       cv_r2 |    cv_rmse | notes                                                 |
|:-----------------------------|:---------------------|:------------------------------------------------|----------:|------------------------:|-----------------------:|-------------------------:|------------:|-----------:|:------------------------------------------------------|
| structural_ridge             | supervised_predictor | True                                            |       500 |              nan        |             nan        |                 0.695848 |   0.117378  |   0.29764  | supervised structural features with linear models     |
| structural_random_forest     | supervised_predictor | True                                            |       500 |              nan        |             nan        |                 0.681862 |   0.0146434 |   0.314485 | supervised structural features with random forests    |
| structural_gradient_boosting | supervised_predictor | True                                            |       500 |              nan        |             nan        |                 0.668985 |  -0.037941  |   0.322768 | supervised structural features with gradient boosting |
| step_count_only              | scalar_proxy         | False                                           |       500 |                0.296579 |               0.211223 |                 0.662008 | nan         | nan        | nan                                                   |
| search_burden_only           | scalar_proxy         | False                                           |       500 |                0.296579 |               0.211223 |                 0.662008 | nan         | nan        | nan                                                   |
| instruction_length_only      | scalar_proxy         | False                                           |       500 |                0.237229 |               0.159974 |                 0.643812 | nan         | nan        | nan                                                   |
| full_atdi                    | scalar_proxy         | False                                           |       500 |                0.245098 |               0.164823 |                 0.640033 | nan         | nan        | nan                                                   |
| dependency_depth_only        | scalar_proxy         | False                                           |       500 |                0.2541   |               0.187728 |                 0.635273 | nan         | nan        | nan                                                   |


## SWE-bench Verified: best subset method by size

|   subset_size | method                      |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |
|--------------:|:----------------------------|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
|            16 | outcome_entropy_oracle      |             0.942358 |                 nan |            0.774436 |            0        |        0.148642  |
|            32 | mid_range_30_70             |             0.96765  |                 nan |            0.836382 |            0        |        0.153425  |
|            64 | hybrid_structure_difficulty |             0.984838 |                 nan |            0.895635 |            0.333333 |        0.0314552 |
|           128 | atdi_stratified             |             0.991686 |                 nan |            0.925485 |            0.666667 |        0.0185597 |
|           256 | mid_range_30_70             |             0.997446 |                 nan |            0.964987 |            0.666667 |        0.0841936 |


## AgentDojo: top prediction baselines

| method                       | method_family             | uses_outcome_labels_for_selection_or_training   |   n_tasks |   spearman_with_failure |   kendall_with_failure |   hard_task_auc_oriented |      cv_r2 |    cv_rmse | notes                                                 |
|:-----------------------------|:--------------------------|:------------------------------------------------|----------:|------------------------:|-----------------------:|-------------------------:|-----------:|-----------:|:------------------------------------------------------|
| text_tfidf                   | supervised_text_predictor | True                                            |       726 |              nan        |             nan        |                 0.894721 |   0.645416 |   0.14193  | controls for textual/template artifacts               |
| structural_random_forest     | supervised_predictor      | True                                            |       726 |              nan        |             nan        |                 0.838063 |   0.547148 |   0.160396 | supervised structural features with random forests    |
| structural_ridge             | supervised_predictor      | True                                            |       726 |              nan        |             nan        |                 0.829566 |   0.495519 |   0.169292 | supervised structural features with linear models     |
| structural_gradient_boosting | supervised_predictor      | True                                            |       726 |              nan        |             nan        |                 0.820135 |   0.535696 |   0.162411 | supervised structural features with gradient boosting |
| read_write_tool_ratio        | scalar_proxy              | False                                           |       726 |                0.489051 |               0.361538 |                 0.760764 | nan        | nan        | nan                                                   |
| safety_exposure_only         | scalar_proxy              | False                                           |       726 |                0.463219 |               0.327554 |                 0.75991  | nan        | nan        | nan                                                   |
| unweighted_structural_index  | scalar_proxy              | False                                           |       726 |                0.511413 |               0.359028 |                 0.753318 | nan        | nan        | nan                                                   |
| atdi_without_safety          | scalar_proxy              | False                                           |       726 |                0.486411 |               0.339982 |                 0.727453 | nan        | nan        | nan                                                   |


## AgentDojo: best subset method by size

|   subset_size | method                      |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |
|--------------:|:----------------------------|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
|            16 | atdi_top_easy               |             0.868132 |        nan          |            0.709402 |            0.666667 |        0.115793  |
|            32 | hybrid_structure_difficulty |             0.924916 |        nan          |            0.754527 |            0.666667 |        0.0794909 |
|            64 | structure_kcenter           |             0.922099 |        nan          |            0.764185 |            1        |        0.0713483 |
|           128 | hybrid_structure_difficulty |             0.956841 |        nan          |            0.827767 |            0.666667 |        0.06448   |
|           256 | family_balanced_random      |             0.980285 |          0.00821621 |            0.902281 |            0.805333 |        0.0313572 |


## SWE-bench + AgentDojo public outcomes: top prediction baselines

| method                       | method_family                 | uses_outcome_labels_for_selection_or_training   |   n_tasks |   spearman_with_failure |   kendall_with_failure |   hard_task_auc_oriented |      cv_r2 |    cv_rmse | notes                                                 |
|:-----------------------------|:------------------------------|:------------------------------------------------|----------:|------------------------:|-----------------------:|-------------------------:|-----------:|-----------:|:------------------------------------------------------|
| text_tfidf                   | supervised_text_predictor     | True                                            |      1226 |              nan        |             nan        |                 0.842607 |   0.451645 |   0.223636 | controls for textual/template artifacts               |
| structural_random_forest     | supervised_predictor          | True                                            |      1226 |              nan        |             nan        |                 0.795213 |   0.390427 |   0.235789 | supervised structural features with random forests    |
| structural_gradient_boosting | supervised_predictor          | True                                            |      1226 |              nan        |             nan        |                 0.77802  |   0.402151 |   0.233511 | supervised structural features with gradient boosting |
| structural_ridge             | supervised_predictor          | True                                            |      1226 |              nan        |             nan        |                 0.774099 |   0.371159 |   0.239487 | supervised structural features with linear models     |
| metadata_only                | supervised_metadata_predictor | True                                            |      1226 |              nan        |             nan        |                 0.752079 |   0.364172 |   0.240813 | controls for benchmark/domain/family bias             |
| safety_exposure_only         | scalar_proxy                  | False                                           |      1226 |                0.442011 |               0.333017 |                 0.71158  | nan        | nan        | nan                                                   |
| read_write_tool_ratio        | scalar_proxy                  | False                                           |      1226 |                0.350032 |               0.261052 |                 0.702783 | nan        | nan        | nan                                                   |
| unweighted_structural_index  | scalar_proxy                  | False                                           |      1226 |                0.213521 |               0.140392 |                 0.673383 | nan        | nan        | nan                                                   |


## SWE-bench + AgentDojo public outcomes: best subset method by size

|   subset_size | method                       |   spearman_rank_mean |   spearman_rank_std |   kendall_rank_mean |   topk_overlap_mean |   score_mae_mean |
|--------------:|:-----------------------------|---------------------:|--------------------:|--------------------:|--------------------:|-----------------:|
|            16 | atdi_median_difficulty       |             0.89492  |        nan          |            0.700497 |            0        |        0.117974  |
|            32 | atdi_median_difficulty       |             0.935014 |        nan          |            0.776804 |            0        |        0.0980428 |
|            64 | atdi_stratified              |             0.921131 |        nan          |            0.771784 |            0.333333 |        0.0641531 |
|           128 | atdi_stratified              |             0.952621 |        nan          |            0.815686 |            0.333333 |        0.0611075 |
|           256 | difficulty_stratified_random |             0.976137 |          0.00774645 |            0.882023 |            0.599333 |        0.0367789 |