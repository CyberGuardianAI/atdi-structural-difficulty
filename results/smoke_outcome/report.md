# Outcome Baseline Comparison

Datasets: demoagent
Outcome rows: 12

| baseline                      | input_type            |   n_tasks |   spearman_failure |   kendall_failure |   ridge_cv_r2 |   ridge_cv_rmse |   rf_cv_r2 |   logit_hard_auc |   rf_hard_auc |
|:------------------------------|:----------------------|----------:|-------------------:|------------------:|--------------:|----------------:|-----------:|-----------------:|--------------:|
| full_atdi                     | scalar_index          |         4 |           0.948683 |          0.912871 |           nan |             nan |        nan |              nan |           nan |
| length_only                   | scalar_index          |         4 |           0.737865 |          0.547723 |           nan |             nan |        nan |              nan |           nan |
| tool_count_only               | scalar_index          |         4 |           0.833333 |          0.8      |           nan |             nan |        nan |              nan |           nan |
| step_count_only               | scalar_index          |         4 |           0.737865 |          0.547723 |           nan |             nan |        nan |              nan |           nan |
| unweighted_atdi               | scalar_index          |         4 |           0.948683 |          0.912871 |           nan |             nan |        nan |              nan |           nan |
| structural_features_full      | numeric_features      |         4 |         nan        |        nan        |           nan |             nan |        nan |              nan |           nan |
| structural_features_no_safety | numeric_features      |         4 |         nan        |        nan        |           nan |             nan |        nan |              nan |           nan |
| metadata_only                 | categorical_metadata  |         4 |         nan        |        nan        |           nan |             nan |        nan |              nan |           nan |
| text_tfidf                    | task_description_text |         4 |         nan        |        nan        |           nan |             nan |        nan |              nan |           nan |