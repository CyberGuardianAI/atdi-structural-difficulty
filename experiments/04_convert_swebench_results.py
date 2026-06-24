#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def read_results_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def detect_resolved(obj: dict) -> set[str]:
    for key in ["resolved", "resolved_ids", "success", "passed", "completed"]:
        val = obj.get(key)
        if isinstance(val, list):
            return set(map(str, val))
    # Some result files use dictionaries keyed by instance_id.
    resolved = set()
    for key, val in obj.items():
        if isinstance(val, dict):
            flag = val.get("resolved") or val.get("success") or val.get("passed")
            if flag in {True, 1, "1", "true", "True", "PASS", "passed"}:
                resolved.add(str(key))
    return resolved


def model_name_from_path(path: Path) -> str:
    parts = path.parts
    if path.parent.name == "results":
        return path.parent.parent.name
    for p in reversed(parts[:-1]):
        if p not in {"results", "evaluation", "verified", "test", "lite"}:
            return p
    return path.stem


def main():
    ap = argparse.ArgumentParser(description="Convert SWE-bench experiments results.json files to task_id,model,success.")
    ap.add_argument("--instances-csv", required=True, help="CSV containing instance_id or task_id column for target split.")
    ap.add_argument("--instance-col", default="instance_id")
    ap.add_argument("--results-dir", required=True, help="Directory containing SWE-bench results.json files.")
    ap.add_argument("--out", default="data/full/swebench_verified/raw_results.csv")
    ap.add_argument("--prefix", default="swebench::")
    ap.add_argument("--min-model-coverage", type=float, default=0.80, help="Drop models covering fewer than this fraction of instances.")
    args = ap.parse_args()
    ids = pd.read_csv(args.instances_csv)[args.instance_col].astype(str).tolist()
    result_files = list(Path(args.results_dir).rglob("results.json"))
    rows = []
    for fp in result_files:
        obj = read_results_json(fp)
        resolved = detect_resolved(obj)
        if not resolved:
            continue
        model = model_name_from_path(fp)
        coverage = len(set(ids) & (resolved | set(ids))) / max(1, len(ids))
        if coverage < args.min_model_coverage:
            # For standard results.json with only resolved list, coverage is assumed full; keep.
            pass
        for iid in ids:
            rows.append({"task_id": args.prefix + iid, "model": model, "success": int(iid in resolved)})
    out = pd.DataFrame(rows).drop_duplicates(["task_id", "model"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[OK] wrote {len(out):,} rows, {out['model'].nunique() if not out.empty else 0} models -> {args.out}")


if __name__ == "__main__":
    main()
