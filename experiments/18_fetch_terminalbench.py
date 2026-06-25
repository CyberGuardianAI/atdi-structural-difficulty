#!/usr/bin/env python
"""Build the Terminal-Bench 2.0 dense model-by-task outcome matrix (third dense axis).

Sources (HuggingFace, public):
  - harborframework/terminal-bench-2.0          : 89 task dirs, each with instruction.md
  - harborframework/terminal-bench-2-leaderboard: per-agent submissions; each agent's
    result.json has stats.evals.*.reward_stats.reward = {reward: [<task>__<trial> ...]},
    from which we recover per-(agent,task) pass-rate over its (4-5) trials.

Outputs (data/full/terminalbench/):
  raw_tasks.csv    : task_id, benchmark, domain, task_family, task_description
  raw_results.csv  : task_id, model, success   (success = per-task pass-rate in [0,1])
"""
from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

TASKS_REPO = "harborframework/terminal-bench-2.0"
LB_REPO = "harborframework/terminal-bench-2-leaderboard"
API = "https://huggingface.co/api/datasets"
RESOLVE = "https://huggingface.co/datasets"
SUB = "submissions/terminal-bench/2.0"
OUT = Path("data/full/terminalbench")
OUT.mkdir(parents=True, exist_ok=True)


def _get(url, retries=3, timeout=40):
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "atdi-fetch"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if a == retries - 1:
                return None
            time.sleep(1.0)


def list_tree(repo, path=""):
    url = f"{API}/{repo}/tree/main/{path}".rstrip("/")
    raw = _get(url)
    return json.loads(raw) if raw else []


def main():
    # ---- 1. task instructions (89) ----
    print("[1] listing task dirs ...", flush=True)
    root = list_tree(TASKS_REPO)
    task_dirs = [e["path"] for e in root if e["type"] == "directory"]
    print(f"    {len(task_dirs)} task dirs")

    def fetch_instruction(task):
        raw = _get(f"{RESOLVE}/{TASKS_REPO}/resolve/main/{task}/instruction.md")
        if raw is None:
            return None
        return dict(task=task, text=raw.decode("utf-8", errors="ignore").strip())

    tasks = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for f in as_completed([ex.submit(fetch_instruction, t) for t in task_dirs]):
            r = f.result()
            if r and r["text"]:
                tasks.append(r)
    print(f"    got {len(tasks)} instructions")
    task_text = {t["task"]: t["text"] for t in tasks}

    # ---- 2. agent submissions ----
    print("[2] listing agent submissions ...", flush=True)
    agents = [e["path"].split("/")[-1] for e in list_tree(LB_REPO, SUB) if e["type"] == "directory"]
    print(f"    {len(agents)} agent submissions")

    def fetch_agent(agent):
        # find the timestamped run dir inside the agent dir
        entries = list_tree(LB_REPO, f"{SUB}/{agent}")
        ts = [e["path"].split("/")[-1] for e in entries if e["type"] == "directory"]
        if not ts:
            return None
        ts = sorted(ts)[-1]  # latest run
        raw = _get(f"{RESOLVE}/{LB_REPO}/resolve/main/{SUB}/{agent}/{ts}/result.json")
        if raw is None:
            return None
        try:
            d = json.loads(raw)
            ev = list(d["stats"]["evals"].values())[0]
            reward = ev["reward_stats"]["reward"]
        except Exception:
            return None
        passed, total = defaultdict(int), defaultdict(int)
        for rv, trials in reward.items():
            for tid in trials:
                task = tid.rsplit("__", 1)[0]
                total[task] += 1
                if float(rv) >= 1.0:
                    passed[task] += 1
        rows = [dict(task=t, model=agent, success=passed[t] / total[t])
                for t in total if total[t] > 0]
        return rows

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(fetch_agent, a) for a in agents]):
            r = f.result()
            done += 1
            if r:
                results.extend(r)
            if done % 20 == 0:
                print(f"    {done}/{len(agents)}", flush=True)
    print(f"    {len(results)} (agent,task) cells")

    # ---- 3. write ATDI-format tables (keep only tasks with instruction text) ----
    res = pd.DataFrame(results)
    res = res[res["task"].isin(task_text)]
    keep_tasks = sorted(res["task"].unique())
    tasks_df = pd.DataFrame([dict(
        task_id=f"terminalbench::{t}", benchmark="terminalbench",
        domain="terminal", task_family="terminal_cli",
        task_description=task_text[t]) for t in keep_tasks])
    res_df = pd.DataFrame(dict(
        task_id="terminalbench::" + res["task"], model=res["model"], success=res["success"]))
    tasks_df.to_csv(OUT / "raw_tasks.csv", index=False)
    res_df.to_csv(OUT / "raw_results.csv", index=False)

    n_models = res_df["model"].nunique()
    n_tasks = tasks_df.shape[0]
    print(f"[OK] terminalbench matrix: {n_tasks} tasks x {n_models} agents, "
          f"{len(res_df)} cells; density={len(res_df)/(n_tasks*n_models):.2f}")
    print("     mean instruction length (words):",
          int(tasks_df['task_description'].str.split().str.len().mean()))


if __name__ == "__main__":
    main()
