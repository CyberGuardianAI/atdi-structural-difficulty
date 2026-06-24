#!/usr/bin/env python
"""External difficulty validation for SWE-bench: does ATDI / failure track the
size of the gold patch? Gold patches come from princeton-nlp/SWE-bench_Verified.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

URL = "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet"
PARQUET = Path("data/full/swebench_verified/swebench_verified_full.parquet")
OUT = Path("results/revision")


def patch_metrics(patch: str) -> dict:
    if not isinstance(patch, str):
        return dict(gold_added=0, gold_deleted=0, gold_lines=0, gold_files=0, gold_hunks=0)
    added = deleted = files = hunks = 0
    for ln in patch.splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            continue
        if ln.startswith("diff --git"):
            files += 1
        elif ln.startswith("@@"):
            hunks += 1
        elif ln.startswith("+"):
            added += 1
        elif ln.startswith("-"):
            deleted += 1
    return dict(gold_added=added, gold_deleted=deleted, gold_lines=added + deleted,
                gold_files=max(files, 1), gold_hunks=hunks)


def main():
    if not PARQUET.exists():
        print("[download] SWE-bench Verified parquet ...")
        PARQUET.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, PARQUET)
    df = pd.read_parquet(PARQUET, columns=["instance_id", "patch", "test_patch"])
    m = df["patch"].apply(patch_metrics).apply(pd.Series)
    df = pd.concat([df[["instance_id"]], m], axis=1)
    df["task_id"] = "swebench::" + df["instance_id"]

    feat = pd.read_csv(OUT / "features_with_atdi.csv")
    feat = feat[feat["task_id"].str.startswith("swebench::")]
    res = pd.read_csv("data/full/swebench_verified/raw_results.csv")
    res["success"] = pd.to_numeric(res["success"], errors="coerce").fillna(0)
    fail = res.groupby("task_id")["success"].mean().rsub(1.0).rename("failure_rate").reset_index()

    j = df.merge(feat[["task_id", "atdi_score", "min_required_steps", "search_burden"]],
                 on="task_id", how="inner").merge(fail, on="task_id", how="inner")
    j.to_csv(OUT / "swebench_goldpatch.csv", index=False)
    print(f"matched {len(j)} SWE-bench tasks with gold patches")

    rows = []
    for a in ["atdi_score", "min_required_steps", "search_burden", "failure_rate"]:
        for b in ["gold_lines", "gold_files", "gold_hunks"]:
            r, p = spearmanr(j[a], j[b])
            rows.append(dict(x=a, y=b, n=len(j), spearman=round(float(r), 3), p=round(float(p), 4)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "swebench_goldpatch_correlations.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
