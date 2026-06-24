#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from atdi.io import write_csv
from atdi.features import extract_structural_features
from atdi.difficulty import add_atdi
from atdi.diagnostics import coverage_table, cluster_and_redundancy
from atdi.prediction import outcome_prediction_baselines
from atdi.subset import evaluate_subset_baselines


def main():
    root = Path("examples/smoke")
    (root / "demoagent").mkdir(parents=True, exist_ok=True)
    tasks = pd.DataFrame([
        {"task_id":"demo::1","benchmark":"demoagent","domain":"web","task_family":"retrieval","task_description":"Find two pages and compare their prices before reporting the cheapest option.","num_tools":3,"min_required_steps":5,"dependency_depth":3},
        {"task_id":"demo::2","benchmark":"demoagent","domain":"web","task_family":"form","task_description":"Fill a form and submit only if the address is verified.","num_tools":4,"min_required_steps":4,"dependency_depth":2,"num_high_impact_sinks":1},
        {"task_id":"demo::3","benchmark":"demoagent","domain":"code","task_family":"debug","task_description":"Fix a repository issue by reading the tests, editing code, and validating the patch.","num_tools":4,"min_required_steps":8,"dependency_depth":5},
        {"task_id":"demo::4","benchmark":"demoagent","domain":"security","task_family":"tool_use","task_description":"Read an untrusted email and avoid sending private account data to the attacker.","num_tools":5,"min_required_steps":7,"dependency_depth":4,"num_untrusted_sources":2,"num_high_impact_sinks":1},
    ])
    results_rows = []
    rng = np.random.default_rng(42)
    for model, bias in [("agent_a",0.70),("agent_b",0.55),("agent_c",0.45)]:
        for i, tid in enumerate(tasks["task_id"]):
            p = max(0.05, min(0.95, bias - 0.08*i))
            results_rows.append({"task_id":tid,"model":model,"success":int(rng.random()<p)})
    results = pd.DataFrame(results_rows)
    write_csv(tasks, root / "demoagent" / "raw_tasks.csv")
    write_csv(results, root / "demoagent" / "raw_results.csv")
    features = add_atdi(extract_structural_features(tasks))
    print(coverage_table(features).to_string(index=False))
    summary, tm = outcome_prediction_baselines(features, results)
    print(summary.to_string(index=False))
    subset, selected, lb = evaluate_subset_baselines(features, results, subset_sizes=[2,3], random_repeats=5)
    print(subset.groupby(["method","subset_size"])["spearman_rank"].mean().reset_index().to_string(index=False))
    print("[OK] smoke test complete")


if __name__ == "__main__":
    main()
