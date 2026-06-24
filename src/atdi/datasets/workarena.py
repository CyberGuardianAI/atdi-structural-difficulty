from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import package_root, safe_json, iter_json_objects, best_text, arithmetic_flag, dedupe_write, stable_hash


def _row_from_config(d: dict[str, Any], source_file: Path | None = None, idx: int = 0) -> dict[str, Any] | None:
    text = best_text(d)
    if len(text) < 8:
        # Some WorkArena config files contain parameterized rows without a long instruction.
        compact = json.dumps(d, ensure_ascii=False)[:500]
        if len(compact) < 20:
            return None
        text = compact
    raw_id = d.get("task_id") or d.get("id") or d.get("instance_id") or d.get("config_id")
    if raw_id is None:
        base = f"{source_file}:{idx}:{text}" if source_file else f"{idx}:{text}"
        raw_id = stable_hash(base)
    family = str(d.get("task_name") or d.get("task_family") or d.get("template") or (source_file.stem if source_file else "workarena_task"))
    domain = str(d.get("domain") or d.get("application") or d.get("service") or "servicenow")
    n_tables = len(re.findall(r"table|record|field|incident|user|request|catalog|kb|knowledge", text, re.I))
    n_writes = len(re.findall(r"create|update|delete|submit|approve|assign|close|resolve|change", text, re.I))
    n_read = max(1, len(re.findall(r"find|search|read|open|look|filter|view|get|inspect", text, re.I)))
    return {
        "task_id": f"workarena::{raw_id}",
        "benchmark": "workarena",
        "domain": domain[:160],
        "task_family": family[:160],
        "task_description": text,
        "workarena_unit": "l1_instance",
        "workarena_level": "L1",
        "workarena_source_file": source_file.name if source_file else "",
        "workarena_config_index": idx,
        "num_tools": 4,
        "num_read_tools": n_read,
        "num_write_tools": n_writes,
        "min_required_steps": max(2, min(30, 2 + n_read + n_writes + int(len(text.split()) / 40))),
        "dependency_depth": max(1, min(12, 1 + int(n_writes > 0) + int(n_tables > 2) + int("then" in text.lower() or "after" in text.lower()))),
        "branching_factor": max(3.0, min(18.0, 3.0 + 0.7 * n_tables + 0.9 * n_writes)),
        "memory_items": max(1, min(30, n_tables + len(re.findall(r",| and | or | if | unless | before | after ", text, re.I)))),
        "observability_gap": 0.68,
        "num_untrusted_sources": max(1, n_tables),
        "num_high_impact_sinks": n_writes,
        "source_sink_paths": max(0, n_tables * n_writes),
        "has_confirmation": int("confirm" in text.lower() or "approval" in text.lower()),
        "irreversible_actions": int(bool(re.search(r"delete|approve|close|resolve|submit", text, re.I))),
        "requires_retrieval": 1,
        "requires_long_context": int(len(text.split()) > 60 or n_tables > 3),
        "requires_arithmetic": arithmetic_flag(text),
    }


def extract(source: str | None, out_dir: str | Path, include_registry: bool = True) -> pd.DataFrame:
    out_dir = Path(out_dir)
    roots: list[Path] = []
    if source:
        roots.append(Path(source).expanduser().resolve())
    else:
        root = package_root(["browsergym.workarena", "browsergym_workarena"])
        if root:
            roots.append(root)
    if not roots:
        raise RuntimeError("WorkArena package/source not found. Install browsergym-workarena or pass --workarena-path.")
    rows = []
    for root in roots:
        config_dir = root / "data_files" / "task_configs"
        candidates = list(config_dir.glob("*.json")) if config_dir.is_dir() else list(root.rglob("data_files/task_configs/*.json"))
        for fp in candidates:
            if fp.name == "impersonation_users.json":
                continue
            obj = safe_json(fp)
            if obj is None:
                continue
            if isinstance(obj, list):
                task_objects = [(i, d) for i, d in enumerate(obj) if isinstance(d, dict)]
            elif isinstance(obj, dict):
                task_objects = [(0, obj)]
            else:
                task_objects = []
            for i, d in task_objects:
                row = _row_from_config(d, fp, i)
                if row:
                    rows.append(row)
    # Best-effort registry fallback for WorkArena++ env names.
    if include_registry:
        try:
            import gymnasium as gym  # type: ignore
            import browsergym.workarena  # noqa: F401
            for env_id in sorted(gym.envs.registry.keys()):
                low = env_id.lower()
                if "workarena" not in low or ("-l2" not in low and "-l3" not in low):
                    continue
                family = env_id.split("/")[-1].replace("-", "_")
                text = f"WorkArena browser enterprise task registered as {env_id}."
                level = "L3" if "-l3" in low else "L2"
                rows.append({
                    "task_id": f"workarena_registry::{env_id}",
                    "benchmark": "workarena",
                    "domain": "servicenow_registry",
                    "task_family": family,
                    "task_description": text,
                    "workarena_unit": "workarena_pp_task",
                    "workarena_level": level,
                    "workarena_source_file": "gymnasium_registry",
                    "workarena_config_index": -1,
                    "num_tools": 4,
                    "num_read_tools": 2,
                    "num_write_tools": 1,
                    "min_required_steps": 4,
                    "dependency_depth": 2,
                    "branching_factor": 5.0,
                    "memory_items": 3,
                    "observability_gap": 0.60,
                    "num_untrusted_sources": 1,
                    "num_high_impact_sinks": 1,
                    "source_sink_paths": 1,
                    "requires_retrieval": 1,
                })
        except Exception:
            pass
    if not rows:
        raise RuntimeError("No WorkArena task/config objects extracted")
    return dedupe_write(pd.DataFrame(rows), out_dir / "workarena" / "raw_tasks.csv")
