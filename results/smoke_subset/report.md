# Subset Selection Baseline Comparison

Datasets: demoagent
Outcome rows: 12

## Mean fidelity

| method                       |   subset_size |   spearman_rank |   kendall_rank |   topk_overlap |   score_mae |
|:-----------------------------|--------------:|----------------:|---------------:|---------------:|------------:|
| benchmark_balanced_random    |             2 |            -0.2 |     -0.0666667 |              1 |   0.25      |
| benchmark_balanced_random    |             3 |             1   |      1         |              1 |   0.0833333 |
| difficulty_stratified_random |             2 |             0.7 |      0.733333  |              1 |   0.25      |
| difficulty_stratified_random |             3 |             1   |      1         |              1 |   0.0833333 |
| hybrid_structure_difficulty  |             2 |            -0.5 |     -0.333333  |              1 |   0.25      |
| hybrid_structure_difficulty  |             3 |             1   |      1         |              1 |   0.0833333 |
| mid_range_30_70              |             2 |             1   |      1         |              1 |   0.25      |
| mid_range_30_70              |             3 |             1   |      1         |              1 |   0.0833333 |
| passrate_median              |             2 |             1   |      1         |              1 |   0.25      |
| passrate_median              |             3 |             1   |      1         |              1 |   0.0833333 |
| random                       |             2 |             0.1 |      0.2       |              1 |   0.25      |
| random                       |             3 |             1   |      1         |              1 |   0.127778  |
| structure_kcenter            |             2 |             1   |      1         |              1 |   0.25      |
| structure_kcenter            |             3 |             1   |      1         |              1 |   0.194444  |