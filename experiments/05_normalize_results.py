#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def load_any(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".json"}:
        if path.suffix.lower() == ".jsonl":
            return pd.read_json(path, lines=True)
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, list):
                    return pd.DataFrame(v)
            return pd.DataFrame([obj])
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description="Normalize arbitrary task-level result files to raw_results.csv.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--task-id-col", required=True)
    ap.add_argument("--success-col", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--benchmark-prefix", default="")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    df = load_any(args.input)
    out = pd.DataFrame({
        "task_id": args.benchmark_prefix + df[args.task_id_col].astype(str),
        "model": args.model_name,
        "success": pd.to_numeric(df[args.success_col], errors="coerce").fillna(0).astype(int).clip(0, 1),
    })
    path = Path(args.output)
    if args.append and path.exists():
        out = pd.concat([pd.read_csv(path), out], ignore_index=True).drop_duplicates(["task_id", "model"], keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"[OK] wrote {len(out):,} rows -> {path}")


if __name__ == "__main__":
    main()
