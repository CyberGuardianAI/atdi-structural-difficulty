from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .helpers import dedupe_write
from ..task_inputs import swe_task_fields


def extract(out_dir: str | Path, dataset_name: str = "SWE-bench/SWE-bench_Verified", split: str = "test") -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError("Install datasets: pip install datasets huggingface_hub") from exc
    ds = load_dataset(dataset_name, split=split)
    rows = []
    for ex in ds:
        iid = str(ex.get("instance_id") or ex.get("id") or ex.get("task_id"))
        repo = str(ex.get("repo") or "unknown_repo")
        problem = str(ex.get("problem_statement") or ex.get("issue") or ex.get("task") or "")
        text = f"Repository: {repo}. Issue: {problem}".strip()
        rows.append({
            "task_id": f"swebench::{iid}",
            "benchmark": "swebench_verified" if "Verified" in dataset_name or "verified" in dataset_name.lower() else "swebench",
            "domain": repo,
            "task_family": "software_issue_resolution",
            **swe_task_fields(text, problem),
        })
    name = "swebench_verified" if "Verified" in dataset_name or "verified" in dataset_name.lower() else "swebench"
    return dedupe_write(pd.DataFrame(rows), Path(out_dir) / name / "raw_tasks.csv")
