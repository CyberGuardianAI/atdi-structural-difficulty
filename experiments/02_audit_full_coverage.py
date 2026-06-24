#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from atdi.io import load_all_tasks, write_csv, write_json

OFFICIAL_NOTES = {
    "webarena_verified": "Official full WebArena-Verified task set should contain 812 tasks; hard subset contains 258 tasks when available.",
    "swebench_verified": "Official SWE-bench Verified split should contain 500 tasks.",
    "assistantbench": "AssistantBench default dataset contains 214 rows: validation 33 and test 181.",
    "agentdojo": "AgentDojo paper reports 97 user tasks and 629 security test cases; this extractor reports package snapshot user/security rows.",
    "workarena": "WorkArena package snapshots vary; audit reports all extracted config/registry rows under the installed version.",
    "miniwob": "MiniWoB++ count is all registered environments in the installed package snapshot.",
}
EXPECTED_MIN = {
    "webarena_verified": 812,
    "swebench_verified": 500,
    "assistantbench": 214,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/full")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out-dir", default="results/full_audit")
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = {}
    for ds in datasets:
        path = Path(args.data_dir) / ds / "raw_tasks.csv"
        if not path.exists():
            rows.append({"dataset": ds, "status": "missing", "rows": 0, "unique_task_id": 0, "note": OFFICIAL_NOTES.get(ds, "")})
            continue
        df = pd.read_csv(path)
        rows.append({
            "dataset": ds,
            "status": "ok" if df["task_id"].nunique() == len(df) else "duplicate_task_ids",
            "rows": len(df),
            "unique_task_id": df["task_id"].nunique(),
            "domains": df["domain"].nunique() if "domain" in df else None,
            "families": df["task_family"].nunique() if "task_family" in df else None,
            "meets_expected_minimum": int(len(df) >= EXPECTED_MIN.get(ds, 0)),
            "note": OFFICIAL_NOTES.get(ds, ""),
        })
        manifest[ds] = {"rows": int(len(df)), "unique_task_id": int(df["task_id"].nunique())}
    audit = pd.DataFrame(rows)
    write_csv(audit, out_dir / "coverage_audit.csv")
    write_json(manifest, out_dir / "data_manifest.json")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
