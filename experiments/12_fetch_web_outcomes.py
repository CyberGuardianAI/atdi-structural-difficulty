#!/usr/bin/env python
"""Build a web-benchmark multi-model per-task outcome matrix from AgentRewardBench.

Source: McGill-NLP/agent-reward-bench (HuggingFace dataset).
 - data/annotations.csv  : expert success labels per (benchmark, task, model)
 - cleaned/.../<task>.json: full trajectories (we Range-fetch only the head to
                            extract the task `goal` string; files are 3-5 MB each)

Outputs (data/full/web_arb/):
 - web_goals.csv          : benchmark, task_id, goal
 - web_outcomes_long.csv  : benchmark, task_id, model, success  (success in {0,1})
 - web_raw_tasks.csv      : ATDI task table (task_id, benchmark, domain,
                            task_family, task_description) for feature extraction
 - web_raw_results.csv    : ATDI results table (task_id, model, success)
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ANNOT = Path("data/full/agentrewardbench_annotations.csv")
OUTDIR = Path("data/full/web_arb")
OUTDIR.mkdir(parents=True, exist_ok=True)
BASE = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/main/cleaned"
GOAL_RE = re.compile(r'"goal":\s*"((?:[^"\\]|\\.)*)"')


def fetch_goal(benchmark, model_name, exp_name, task_id, n_bytes=12000, retries=2):
    url = f"{BASE}/{benchmark}/{model_name}/{exp_name}/{task_id}.json"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n_bytes}"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                head = r.read().decode("utf-8", errors="ignore")
            m = GOAL_RE.search(head)
            if m:
                try:
                    return json.loads('"' + m.group(1) + '"')
                except Exception:
                    return m.group(1)
            return None
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.8)


def main():
    a = pd.read_csv(ANNOT)
    # --- outcome matrix: aggregate annotators per (benchmark, task, model) ---
    a = a[a["trajectory_success"].isin(["Successful", "Unsuccessful"])].copy()
    a["success"] = (a["trajectory_success"] == "Successful").astype(int)
    long = (a.groupby(["benchmark", "task_id", "model_name"])["success"]
            .mean().reset_index())
    long["success"] = (long["success"] >= 0.5).astype(int)  # majority vote
    long = long.rename(columns={"model_name": "model"})
    long.to_csv(OUTDIR / "web_outcomes_long.csv", index=False)

    # --- goals: one trajectory per (benchmark, task) ---
    uniq = (long.sort_values(["benchmark", "task_id", "model"])
            .drop_duplicates(["benchmark", "task_id"]))
    # prefer gpt-4o trajectory when available (smaller / text goal identical anyway)
    pref = (long[long["model"].str.contains("gpt-4o")]
            .drop_duplicates(["benchmark", "task_id"]))
    chosen = pd.concat([pref, uniq]).drop_duplicates(["benchmark", "task_id"])
    # need exp_name + model for the path
    key = a.drop_duplicates(["benchmark", "task_id", "model_name", "exp_name"])[
        ["benchmark", "task_id", "model_name", "exp_name"]]
    chosen = chosen.merge(key, left_on=["benchmark", "task_id", "model"],
                          right_on=["benchmark", "task_id", "model_name"], how="left")

    n = len(chosen)
    print(f"[fetch] {n} task goals via parallel Range requests ...", flush=True)
    rows = list(chosen.itertuples())

    def work(row):
        g = fetch_goal(row.benchmark, row.model_name, row.exp_name, row.task_id)
        return dict(benchmark=row.benchmark, task_id=row.task_id, goal=g)

    goals = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(work, r) for r in rows]
        for f in as_completed(futs):
            goals.append(f.result())
            done += 1
            if done % 50 == 0:
                print(f"   {done}/{n}", flush=True)
    gdf = pd.DataFrame(goals)
    gdf.to_csv(OUTDIR / "web_goals.csv", index=False)
    got = gdf["goal"].notna().sum()
    print(f"[fetch] obtained {got}/{n} goals")

    # --- ATDI-format task + result tables (drop tasks with no goal) ---
    gdf = gdf.dropna(subset=["goal"])
    gdf = gdf[gdf["goal"].astype(str).str.len() > 0]
    tasks = pd.DataFrame(dict(
        task_id=gdf["benchmark"] + "::" + gdf["task_id"],
        benchmark=gdf["benchmark"],
        domain=gdf["benchmark"],
        task_family=gdf["benchmark"],
        task_description=gdf["goal"].astype(str),
    ))
    tasks.to_csv(OUTDIR / "web_raw_tasks.csv", index=False)

    res = long.merge(gdf[["benchmark", "task_id"]], on=["benchmark", "task_id"], how="inner")
    res = pd.DataFrame(dict(
        task_id=res["benchmark"] + "::" + res["task_id"],
        model=res["model"],
        success=res["success"],
    ))
    res.to_csv(OUTDIR / "web_raw_results.csv", index=False)
    print("[A/B/C ready] tasks:", len(tasks), "| outcome rows:", len(res))
    print(tasks.groupby("benchmark").size().to_string())


if __name__ == "__main__":
    main()
