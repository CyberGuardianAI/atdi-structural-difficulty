#!/usr/bin/env python
"""Bootstrap intervals for the camera-ready headline recoverability table.

Reads the released out-of-fold predictions (nested_predictions.csv.gz), averages the
three outer seeds per task exactly as in nested_metrics.csv, and resamples
  * tasks, for random-task splits, and
  * whole groups (repository / suite x base user task / task category), for
    group-held-out splits,
2,000 times with a fixed seed. No model is refit. CPU only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return np.nan if ss == 0 else 1.0 - ((y - p) ** 2).sum() / ss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results/dtdi_reviewer_20261201")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    pred = pd.read_csv(args.results / "nested_predictions.csv.gz")
    studies = ["swebench", "agentdojo", "terminalbench", "workarena", "webarena", "visualwebarena", "assistantbench"]
    pred = pred[pred.study.isin(studies) & pred.target_name.eq("failure_rate")]
    rows = []
    for (study, modality, split), g in pred.groupby(["study", "modality", "split"]):
        task = g.groupby("task_id").agg(y=("target", "first"), p=("prediction", "mean"),
                                        grp=("group", "first")).reset_index()
        y, p = task.y.to_numpy(), task.p.to_numpy()
        rng = np.random.default_rng(args.seed)
        if split == "random":
            units = [np.array([i]) for i in range(len(task))]
        else:
            units = [idx.to_numpy() for _, idx in task.groupby("grp").groups.items()]
        draws = []
        for _ in range(args.draws):
            pick = rng.integers(0, len(units), len(units))
            ix = np.concatenate([units[k] for k in pick])
            draws.append(r2(y[ix], p[ix]))
        draws = np.array(draws, dtype=float)
        rows.append(dict(study=study, modality=modality, split=split, n_tasks=len(task),
                         n_resampling_units=len(units), r2=r2(y, p),
                         r2_lo=np.nanpercentile(draws, 2.5), r2_hi=np.nanpercentile(draws, 97.5)))
    out = pd.DataFrame(rows).sort_values(["study", "split", "modality"])
    out.to_csv(args.results / "headline_bootstrap_intervals.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
