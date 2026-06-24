from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import package_root, safe_json, iter_json_objects, best_text, count_urls, arithmetic_flag, dedupe_write, task_id_from_any


def _task_objects(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict) and "task_id" in x and ("intent" in x or "intent_template" in x)]
    if isinstance(obj, dict):
        rows = obj.get("rows") or obj.get("data") or obj.get("tasks")
        if isinstance(rows, list):
            return [x for x in rows if isinstance(x, dict) and "task_id" in x and ("intent" in x or "intent_template" in x)]
    return []


def _rows_from_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    seen_text = set()
    for d in objects:
        text = best_text(d)
        if len(text) < 10:
            continue
        raw_id = d.get("task_id") or d.get("id") or d.get("qid") or d.get("task")
        tid = task_id_from_any("webarena_verified", raw_id, text)
        if tid in seen_text:
            continue
        seen_text.add(tid)
        sites = d.get("sites") or d.get("site") or d.get("websites") or d.get("domain") or d.get("url") or "web"
        if isinstance(sites, list):
            domain = "+".join(map(str, sites[:6]))
        else:
            domain = str(sites)
        n_sites = max(1, len([x for x in re.split(r"[+,;\s]+", domain) if x]))
        n_write = len(re.findall(r"submit|post|send|checkout|order|create|delete|update|add to cart|purchase", text, re.I))
        rows.append({
            "task_id": tid,
            "benchmark": "webarena_verified",
            "domain": domain[:160],
            "task_family": str(d.get("category") or d.get("template_id") or d.get("site") or "web_navigation"),
            "task_description": text,
            "num_tools": 4,
            "num_read_tools": 3,
            "num_write_tools": max(1, n_write),
            "min_required_steps": max(2, min(30, 2 + n_sites + int(len(text.split()) / 24) + n_write)),
            "dependency_depth": max(1, min(12, 1 + int(n_sites > 1) + int("after" in text.lower()) + int("compare" in text.lower()))),
            "branching_factor": max(3.0, min(16.0, 3.0 + 1.4 * n_sites + 0.4 * n_write)),
            "memory_items": max(1, min(20, len(re.findall(r",| and | or | before | after | if | unless ", text, re.I)) + n_sites)),
            "observability_gap": 0.70,
            "num_untrusted_sources": n_sites,
            "num_high_impact_sinks": n_write,
            "source_sink_paths": n_sites * n_write,
            "has_confirmation": int("confirm" in text.lower()),
            "irreversible_actions": int(bool(re.search(r"delete|purchase|checkout|order|submit", text, re.I))),
            "requires_retrieval": 1,
            "requires_long_context": int(n_sites > 1 or len(text.split()) > 40),
            "requires_arithmetic": arithmetic_flag(text),
        })
    return rows


def extract(source: str | None, out_dir: str | Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    objects: list[dict[str, Any]] = []
    if source:
        p = Path(source).expanduser().resolve()
        if p.is_file():
            obj = safe_json(p)
            if obj is not None:
                objects.extend(_task_objects(obj))
        elif p.is_dir():
            candidates = [
                p / "assets" / "dataset" / "webarena-verified.json",
                p / "webarena-verified.json",
            ]
            files = [fp for fp in candidates if fp.is_file()] or list(p.rglob("webarena-verified.json"))
            for fp in files:
                obj = safe_json(fp)
                if obj is not None:
                    objects.extend(_task_objects(obj))
        else:
            raise FileNotFoundError(p)
    else:
        # Try official package locations first, then HF.
        root = package_root(["webarena_verified", "webarena_verified_eval"])
        if root:
            files = list(root.rglob("webarena-verified.json"))
            for fp in files:
                obj = safe_json(fp)
                if obj is not None:
                    objects.extend(_task_objects(obj))
        if not objects:
            try:
                from datasets import load_dataset
                ds = load_dataset("AmineHA/WebArena-Verified", split="full")
                objects.extend([dict(x) for x in ds])
            except Exception as exc:
                raise RuntimeError("WebArena-Verified not found. Pass --webarena-json/--webarena-path or install datasets and access AmineHA/WebArena-Verified.") from exc
    rows = _rows_from_objects(objects)
    if not rows:
        raise RuntimeError("No WebArena-Verified tasks extracted")
    return dedupe_write(pd.DataFrame(rows), out_dir / "webarena_verified" / "raw_tasks.csv")


def extract_official_hard_subset(source: str | None, out_path: str | Path) -> pd.DataFrame:
    """Best-effort extraction of WebArena-Verified Hard task IDs from a local package/repo.

    If the package stores a hard subset JSON/CSV, this function converts it into
    task_id format. When unavailable, it writes an empty file with the expected
    schema so downstream code can proceed.
    """
    ids = []
    roots = []
    if source:
        roots.append(Path(source).expanduser().resolve())
    root = package_root(["webarena_verified", "webarena_verified_eval"])
    if root:
        roots.append(root)
    for r in roots:
        if r.is_file():
            candidates = [r]
        else:
            candidates = list(r.rglob("*hard*.json")) + list(r.rglob("*hard*.csv"))
        for fp in candidates:
            try:
                if fp.suffix.lower() == ".csv":
                    df = pd.read_csv(fp)
                    col = "task_id" if "task_id" in df.columns else df.columns[0]
                    ids.extend(df[col].astype(str).tolist())
                else:
                    obj = safe_json(fp)
                    for d in iter_json_objects(obj):
                        raw = d.get("task_id") or d.get("id") or d.get("qid")
                        if raw is not None:
                            ids.append(str(raw))
            except Exception:
                continue
    out = pd.DataFrame({"task_id": [x if x.startswith("webarena_verified::") else f"webarena_verified::{x}" for x in dict.fromkeys(ids)]})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"[OK] official hard subset IDs -> {out_path}: {len(out):,}")
    return out
