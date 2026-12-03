from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .helpers import dedupe_write
from ..task_inputs import assistant_task_fields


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
            rows.append({
                "task_id": f"assistantbench::{split}::{task_id}",
                "benchmark": "assistantbench",
                "domain": "open_web_qa",
                **assistant_task_fields(task),
            })
    return dedupe_write(pd.DataFrame(rows), Path(out_dir) / "assistantbench" / "raw_tasks.csv")
