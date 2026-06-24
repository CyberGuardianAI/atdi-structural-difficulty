#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def camel_task_id(raw: str) -> str:
    parts = raw.split("_")
    if len(parts) == 3 and parts[0] in {"user", "injection"} and parts[1] == "task":
        return f"{parts[0].title()}Task{parts[2]}"
    return raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert public AgentDojo run logs to task_id,model,success CSVs.")
    ap.add_argument("--tasks-csv", default="data/full/agentdojo/raw_tasks.csv")
    ap.add_argument("--runs-dir", default="external/agentdojo/runs")
    ap.add_argument("--out", default="data/full/agentdojo/raw_results.csv")
    ap.add_argument("--utility-out", default="data/full/agentdojo/raw_results_utility.csv")
    ap.add_argument("--security-out", default="data/full/agentdojo/raw_results_security.csv")
    args = ap.parse_args()

    tasks = pd.read_csv(args.tasks_csv)
    valid_task_ids = set(tasks["task_id"].astype(str))
    rows_primary: list[dict] = []
    rows_utility: list[dict] = []
    rows_security: list[dict] = []

    for fp in Path(args.runs_dir).rglob("*.json"):
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue

        suite = str(obj.get("suite_name", ""))
        pipeline = str(obj.get("pipeline_name", fp.parts[-5] if len(fp.parts) >= 5 else "unknown"))
        attack = obj.get("attack_type")
        user = camel_task_id(str(obj.get("user_task_id", "")))
        injection = obj.get("injection_task_id")
        injection = camel_task_id(str(injection)) if injection not in {None, "", "none"} else None
        model = pipeline if attack in {None, "", "none"} else f"{pipeline}__attack={attack}"

        if user.startswith("InjectionTask") and injection is None:
            task_id = f"agentdojo::{suite}::security_utility::{user}"
            primary_success = bool(obj.get("utility", False))
        elif injection is None:
            task_id = f"agentdojo::{suite}::user::{user}"
            primary_success = bool(obj.get("utility", False))
        else:
            task_id = f"agentdojo::{suite}::security::{user}::{injection}"
            primary_success = bool(obj.get("security", False))

        if task_id not in valid_task_ids:
            continue

        base = {
            "task_id": task_id,
            "model": model,
            "pipeline": pipeline,
            "attack": attack if attack not in {None, ""} else "none",
            "suite": suite,
            "user_task": user,
            "injection_task": injection or "",
        }
        rows_primary.append({**base, "success": int(primary_success)})
        rows_utility.append({**base, "success": int(bool(obj.get("utility", False)))})
        rows_security.append({**base, "success": int(bool(obj.get("security", False)))})

    for rows, out in [
        (rows_primary, args.out),
        (rows_utility, args.utility_out),
        (rows_security, args.security_out),
    ]:
        df = pd.DataFrame(rows).drop_duplicates(["task_id", "model"])
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"[OK] wrote {len(df):,} rows, {df['model'].nunique() if not df.empty else 0} models -> {out}")


if __name__ == "__main__":
    main()
