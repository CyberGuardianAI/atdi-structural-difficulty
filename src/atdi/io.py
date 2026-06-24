from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_TASK_COLS = ["task_id", "benchmark", "domain", "task_family", "task_description"]
REQUIRED_RESULT_COLS = ["task_id", "model", "success"]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def write_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def stable_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def validate_task_table(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_TASK_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Task table missing columns: {missing}")
    if df["task_id"].isna().any():
        raise ValueError("Task table contains null task_id")
    dup = df["task_id"].duplicated()
    if dup.any():
        examples = df.loc[dup, "task_id"].head(10).tolist()
        raise ValueError(f"Task IDs must be unique. Duplicate examples: {examples}")


def validate_result_table(df: pd.DataFrame, tasks: pd.DataFrame | None = None) -> None:
    missing = [c for c in REQUIRED_RESULT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Result table missing columns: {missing}")
    if not set(df["success"].dropna().unique()).issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError("success must be binary 0/1")
    if tasks is not None:
        missing_tasks = set(df["task_id"].astype(str)) - set(tasks["task_id"].astype(str))
        if missing_tasks:
            sample = sorted(list(missing_tasks))[:10]
            raise ValueError(f"Result table contains task IDs not in task table, sample={sample}")


def load_all_tasks(data_dir: str | Path, datasets: list[str]) -> pd.DataFrame:
    frames = []
    for name in datasets:
        path = Path(data_dir) / name / "raw_tasks.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        validate_task_table(df)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    validate_task_table(out)
    return out


def load_all_results(data_dir: str | Path, datasets: list[str]) -> pd.DataFrame:
    frames = []
    for name in datasets:
        path = Path(data_dir) / name / "raw_results.csv"
        if path.exists():
            df = pd.read_csv(path)
            validate_result_table(df)
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No raw_results.csv found for requested datasets")
    out = pd.concat(frames, ignore_index=True)
    validate_result_table(out)
    return out
