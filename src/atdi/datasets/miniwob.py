from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .helpers import dedupe_write


def extract(out_dir: str | Path) -> pd.DataFrame:
    try:
        import gymnasium as gym
        try:
            import miniwob  # noqa: F401
        except Exception:
            pass
        try:
            import browsergym.miniwob  # noqa: F401
        except Exception:
            pass
    except Exception as exc:
        raise RuntimeError("Install MiniWoB extras: pip install gymnasium miniwob browsergym-miniwob") from exc
    rows = []
    for env_id in sorted(gym.envs.registry.keys()):
        if "miniwob" not in env_id.lower():
            continue
        family = re.sub(r"[-_/]v\d+$", "", env_id.split("/")[-1]).replace("-", "_")
        write = int(any(x in family for x in ["click", "enter", "login", "submit", "email", "form", "book", "choose", "drag", "use"] ))
        retrieval = int(any(x in family for x in ["search", "find", "email", "table", "social", "terminal", "book", "grid"] ))
        arithmetic = int(any(x in family for x in ["count", "sum", "number", "date", "compare"] ))
        rows.append({
            "task_id": f"miniwob::{env_id}",
            "benchmark": "miniwob",
            "domain": "synthetic_browser_ui",
            "task_family": family,
            "task_description": f"MiniWoB++ browser UI task environment: {env_id}. Task family inferred from environment id: {family}.",
            "num_tools": 3,
            "num_read_tools": 2,
            "num_write_tools": 1,
            "min_required_steps": max(1, min(14, 1 + len(family.split("_")) + write + retrieval)),
            "dependency_depth": max(1, min(7, 1 + retrieval + int("multi" in family or "book" in family or "email" in family))),
            "branching_factor": 4.0,
            "memory_items": max(0, min(10, len(family.split("_")) - 1 + retrieval)),
            "observability_gap": 0.30,
            "num_untrusted_sources": retrieval,
            "num_high_impact_sinks": write,
            "source_sink_paths": retrieval * write,
            "requires_retrieval": retrieval,
            "requires_long_context": 0,
            "requires_arithmetic": arithmetic,
        })
    if not rows:
        raise RuntimeError("No MiniWoB environments found in Gymnasium registry")
    return dedupe_write(pd.DataFrame(rows), Path(out_dir) / "miniwob" / "raw_tasks.csv")
