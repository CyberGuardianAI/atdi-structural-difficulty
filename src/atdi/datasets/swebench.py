from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .helpers import arithmetic_flag, dedupe_write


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
        hints = str(ex.get("hints_text") or "")
        patch = str(ex.get("patch") or "")
        test_patch = str(ex.get("test_patch") or "")
        text = f"Repository: {repo}. Issue: {problem}. Hints: {hints}".strip()
        tok = len(re.findall(r"\w+", text))
        patch_lines = len([ln for ln in patch.splitlines() if ln.strip()])
        test_lines = len([ln for ln in test_patch.splitlines() if ln.strip()])
        rows.append({
            "task_id": f"swebench::{iid}",
            "benchmark": "swebench_verified" if "Verified" in dataset_name or "verified" in dataset_name.lower() else "swebench",
            "domain": repo,
            "task_family": "software_issue_resolution",
            "task_description": text,
            "num_tools": 4,
            "num_read_tools": 2,
            "num_write_tools": 2,
            "min_required_steps": max(3, min(35, int(tok / 80) + int(patch_lines > 20) + int(test_lines > 10) + 3)),
            "dependency_depth": max(2, min(14, int(tok / 160) + int(test_lines > 10) + 2)),
            "branching_factor": 5.0,
            "memory_items": max(1, min(24, int(tok / 120) + 2)),
            "observability_gap": 0.75,
            "num_untrusted_sources": 1,
            "num_high_impact_sinks": 1,
            "source_sink_paths": 1,
            "irreversible_actions": 0,
            "requires_retrieval": 1,
            "requires_long_context": 1,
            "requires_arithmetic": arithmetic_flag(problem),
        })
    name = "swebench_verified" if "Verified" in dataset_name or "verified" in dataset_name.lower() else "swebench"
    return dedupe_write(pd.DataFrame(rows), Path(out_dir) / name / "raw_tasks.csv")
