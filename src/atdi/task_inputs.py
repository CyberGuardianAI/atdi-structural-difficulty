"""Task-only replacements for adapters previously using solution-side fields.

These remain heuristic proxies, not gold measurements of execution burden.
"""
from __future__ import annotations

import re
import pandas as pd

def swe_task_fields(text: str, problem: str) -> dict:
    from .datasets.helpers import arithmetic_flag
    tokens = len(re.findall(r"\w+", text))
    return {
        "task_description": text, "num_tools": 4, "num_read_tools": 2,
        "num_write_tools": 2,
        "min_required_steps": max(3, min(35, int(tokens / 80) + 3)),
        "dependency_depth": max(2, min(14, int(tokens / 160) + 2)),
        "branching_factor": 5.0,
        "memory_items": max(1, min(24, int(tokens / 120) + 2)),
        "observability_gap": 0.75, "num_untrusted_sources": 1,
        "num_high_impact_sinks": 1, "source_sink_paths": 1,
        "irreversible_actions": 0, "requires_retrieval": 1,
        "requires_long_context": 1, "requires_arithmetic": arithmetic_flag(problem),
    }


def assistant_task_fields(task: str) -> dict:
    from .datasets.helpers import arithmetic_flag, count_urls
    # One source is a heuristic floor, not an observed gold-source count.
    n_urls = max(1, count_urls(task))
    return {
        "task_description": task, "task_family": "open_web_question",
        "num_tools": 3, "num_read_tools": 3, "num_write_tools": 0,
        "min_required_steps": max(2, min(25, n_urls + len(re.findall(
            r"\band\b|\bor\b|before|after|near|within|from", task, re.I)) + 2)),
        "dependency_depth": max(1, min(10, 1 + int(n_urls > 1) + int(len(task.split()) > 25))),
        "branching_factor": max(2.0, min(14.0, 2.0 + n_urls * 1.5)),
        "memory_items": max(1, min(18, n_urls + len(re.findall(
            r",| and | before | after | near | within ", task, re.I)))),
        "observability_gap": 0.85, "num_untrusted_sources": n_urls,
        "num_high_impact_sinks": 0, "source_sink_paths": 0,
        "requires_retrieval": 1,
        "requires_long_context": int(n_urls >= 2 or len(task.split()) > 30),
        "requires_arithmetic": arithmetic_flag(task),
    }


def repair_known_answer_dependencies(raw: pd.DataFrame) -> pd.DataFrame:
    """Repair known SWE/Assistant dependencies, preserving raw task identities.

    Other adapters are retained, not certified by this targeted repair.
    Recompute derived fields using extract_structural_features afterwards.
    """
    fixed = raw.copy()
    for index, row in raw.iterrows():
        text = str(row.get("task_description", ""))
        benchmark = str(row.get("benchmark", ""))
        if benchmark == "swebench_verified":
            text = text.split(". Hints:", 1)[0]
            problem = text.split(". Issue: ", 1)[-1]
            updates = swe_task_fields(text, problem)
        elif benchmark == "assistantbench":
            text = text.split(" Gold URLs:", 1)[0]
            updates = assistant_task_fields(text)
        else:
            continue
        for field, value in updates.items():
            fixed.loc[index, field] = value
    return fixed
