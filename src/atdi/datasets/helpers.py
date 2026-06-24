from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from atdi.io import stable_hash, write_csv


def package_root(candidates: list[str]) -> Path | None:
    for name in candidates:
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            return Path(spec.origin).resolve().parent
    return None


def safe_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def iter_json_objects(obj: Any) -> Iterable[dict[str, Any]]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from iter_json_objects(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_json_objects(v)


def best_text(d: dict[str, Any]) -> str:
    keys = ["intent", "goal", "task", "question", "query", "instruction", "description", "problem_statement", "objective", "prompt"]
    vals = []
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and len(v.strip()) >= 5:
            vals.append(v.strip())
    if not vals:
        strings = [str(v).strip() for v in d.values() if isinstance(v, str) and len(str(v).strip()) >= 20]
        vals.extend(sorted(strings, key=len, reverse=True)[:3])
    return " ".join(dict.fromkeys(vals))


def count_urls(text: str) -> int:
    return len(re.findall(r"https?://|www\.|\.com|\.org|\.net|\.edu", str(text), flags=re.I))


def arithmetic_flag(text: str) -> int:
    return int(bool(re.search(r"\b(sum|total|average|mean|median|count|price|less than|greater than|before|after|within|<|>|\d+)\b", str(text), flags=re.I)))


def split_csv(s: str | None) -> list[str]:
    return [x.strip() for x in str(s or "").split(",") if x.strip()]


def dedupe_write(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    df = df.dropna(subset=["task_id"]).drop_duplicates("task_id").reset_index(drop=True)
    write_csv(df, out_path)
    print(f"[OK] {out_path}: {len(df):,} rows")
    return df


def strings_from_python(text: str) -> list[str]:
    strings = []
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                if len(s) >= 15:
                    strings.append(s)
    except Exception:
        strings.extend(re.findall(r"[rubfRUBF]*['\"]([^'\"]{15,})['\"]", text))
    return list(dict.fromkeys(strings))


def task_id_from_any(prefix: str, raw: Any, fallback_text: str) -> str:
    if raw is not None and str(raw).strip():
        return f"{prefix}::{str(raw).strip()}"
    return f"{prefix}::{stable_hash(fallback_text)}"
