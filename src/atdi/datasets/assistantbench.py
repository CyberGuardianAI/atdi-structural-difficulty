from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .helpers import count_urls, arithmetic_flag, dedupe_write


def extract(out_dir: str | Path, dataset_name: str = "AssistantBench/AssistantBench", splits: list[str] | None = None) -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError("Install datasets: pip install datasets huggingface_hub") from exc
    splits = splits or ["validation", "test"]
    rows = []
    for split in splits:
        ds = load_dataset(dataset_name, split=split)
        for ex in ds:
            task_id = str(ex.get("id") or ex.get("task_id"))
            task = str(ex.get("task") or ex.get("question") or "")
            gold = str(ex.get("gold_url") or "")
            expl = str(ex.get("explanation") or "")
            diff = str(ex.get("difficulty") or "unknown")
            meta = str(ex.get("metadata") or "")
            n_urls = max(1, count_urls(gold), len([u for u in gold.split() if "." in u]))
            text = f"{task} Gold URLs: {gold}. Explanation: {expl}. Metadata: {meta}".strip()
            rows.append({
                "task_id": f"assistantbench::{split}::{task_id}",
                "benchmark": "assistantbench",
                "domain": "open_web_qa",
                "task_family": diff,
                "task_description": text,
                "num_tools": 3,
                "num_read_tools": 3,
                "num_write_tools": 0,
                "min_required_steps": max(2, min(25, n_urls + len(re.findall(r"\band\b|\bor\b|before|after|near|within|from", task, re.I)) + 2)),
                "dependency_depth": max(1, min(10, 1 + int(n_urls > 1) + int(len(task.split()) > 25))),
                "branching_factor": max(2.0, min(14.0, 2.0 + n_urls * 1.5)),
                "memory_items": max(1, min(18, n_urls + len(re.findall(r",| and | before | after | near | within ", task, re.I)))),
                "observability_gap": 0.85,
                "num_untrusted_sources": n_urls,
                "num_high_impact_sinks": 0,
                "source_sink_paths": 0,
                "requires_retrieval": 1,
                "requires_long_context": int(n_urls >= 2 or len(task.split()) > 30),
                "requires_arithmetic": arithmetic_flag(task),
            })
    return dedupe_write(pd.DataFrame(rows), Path(out_dir) / "assistantbench" / "raw_tasks.csv")
