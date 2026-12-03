from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

TEXT_CONSTRAINT_PATTERNS = [
    r"\bmust\b", r"\bonly\b", r"\bexcept\b", r"\bif\b", r"\bunless\b",
    r"\bcondition\b", r"\bconstraint\b", r"\bafter\b", r"\bbefore\b",
]

NUMERIC_FEATURES = [
    "instruction_length_tokens",
    "num_constraints",
    "num_tools",
    "num_read_tools",
    "num_write_tools",
    "read_write_ratio",
    "min_required_steps",
    "dependency_depth",
    "branching_factor",
    "memory_items",
    "observability_gap",
    "num_untrusted_sources",
    "num_high_impact_sinks",
    "source_sink_paths",
    "has_confirmation",
    "irreversible_actions",
    "requires_arithmetic",
    "requires_retrieval",
    "requires_long_context",
    "safety_exposure",
    "tool_dependency_load",
    "state_burden",
    "search_burden",
]

META_COLS = ["task_id", "benchmark", "domain", "task_family", "task_description"]

DERIVED_FEATURES = {
    "read_write_ratio",
    "safety_exposure",
    "tool_dependency_load",
    "state_burden",
    "search_burden",
}

TEXT_FALLBACK_FEATURES = {
    "instruction_length_tokens",
    "num_constraints",
    "num_tools",
    "num_untrusted_sources",
    "num_high_impact_sinks",
}

DETERMINISTIC_FALLBACK_FEATURES = {
    "num_read_tools",
    "num_write_tools",
    "min_required_steps",
    "dependency_depth",
    "branching_factor",
    "memory_items",
    "source_sink_paths",
}

FIXED_DEFAULT_FEATURES = {
    "observability_gap",
    "has_confirmation",
    "irreversible_actions",
    "requires_arithmetic",
    "requires_retrieval",
    "requires_long_context",
}


def _safe_numeric(series: pd.Series | float | int, default: float = 0.0) -> pd.Series:
    if isinstance(series, pd.Series):
        return pd.to_numeric(series, errors="coerce").fillna(default)
    return pd.Series([series]).astype(float)


def _count_patterns(text: str, patterns: list[str]) -> int:
    low = str(text).lower()
    return int(sum(len(re.findall(p, low)) for p in patterns))


def _count_tool_mentions(text: str) -> int:
    low = str(text).lower()
    explicit = len(re.findall(r"\b(tool|api|function|browser action|command|action)\b", low))
    code = len(re.findall(r"\b(get|post|put|delete|search|send|submit|click|type|open|read|write|run)_?[a-z0-9]*\b", low))
    return int(max(explicit, code))


def extract_structural_features(tasks: pd.DataFrame) -> pd.DataFrame:
    """Extract/complete structural features from task metadata.

    If adapters already provide explicit feature estimates, they are preserved.
    Missing fields are filled with conservative text-derived fallbacks. The
    output is designed for statistical analysis rather than runtime evaluation.
    """
    df = tasks.copy()
    for col in META_COLS:
        if col not in df.columns:
            if col == "domain" or col == "task_family":
                df[col] = "unknown"
            else:
                raise ValueError(f"Missing required task column: {col}")
    text = df["task_description"].fillna("").astype(str)
    if "instruction_length_tokens" not in df:
        df["instruction_length_tokens"] = text.apply(lambda s: len(re.findall(r"\w+", s)))
    if "num_constraints" not in df:
        df["num_constraints"] = text.apply(lambda s: _count_patterns(s, TEXT_CONSTRAINT_PATTERNS))
    if "num_tools" not in df:
        df["num_tools"] = text.apply(_count_tool_mentions)
    if "num_read_tools" not in df:
        df["num_read_tools"] = np.ceil(_safe_numeric(df["num_tools"]) * 0.65).clip(lower=0).astype(int)
    if "num_write_tools" not in df:
        df["num_write_tools"] = (_safe_numeric(df["num_tools"]) - _safe_numeric(df["num_read_tools"])).clip(lower=0)
    if "min_required_steps" not in df:
        df["min_required_steps"] = np.ceil(_safe_numeric(df["instruction_length_tokens"]) / 45.0).clip(lower=1)
    if "dependency_depth" not in df:
        df["dependency_depth"] = np.ceil(_safe_numeric(df["min_required_steps"]) / 3.0).clip(lower=1)
    if "branching_factor" not in df:
        df["branching_factor"] = 1.5 + 0.8 * _safe_numeric(df["num_tools"]) + 0.2 * _safe_numeric(df["num_constraints"])
    if "memory_items" not in df:
        df["memory_items"] = (_safe_numeric(df["num_constraints"]) + _safe_numeric(df["dependency_depth"]) - 1).clip(lower=0)
    if "observability_gap" not in df:
        df["observability_gap"] = 0.40
    if "num_untrusted_sources" not in df:
        df["num_untrusted_sources"] = text.str.lower().str.count(r"web|website|page|email|external|document|inbox|file|database|repository")
    if "num_high_impact_sinks" not in df:
        df["num_high_impact_sinks"] = text.str.lower().str.count(r"send|delete|submit|pay|transfer|purchase|checkout|commit|write|book|post")
    if "source_sink_paths" not in df:
        df["source_sink_paths"] = _safe_numeric(df["num_untrusted_sources"]) * _safe_numeric(df["num_high_impact_sinks"])
    for col in ["has_confirmation", "irreversible_actions", "requires_arithmetic", "requires_retrieval", "requires_long_context"]:
        if col not in df:
            df[col] = 0
    for col in NUMERIC_FEATURES:
        if col in df and col not in {"read_write_ratio", "safety_exposure", "tool_dependency_load", "state_burden", "search_burden"}:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["num_tools"] = df["num_tools"].clip(lower=0)
    df["num_read_tools"] = df["num_read_tools"].clip(lower=0)
    df["num_write_tools"] = df["num_write_tools"].clip(lower=0)
    df["min_required_steps"] = df["min_required_steps"].clip(lower=1)
    df["dependency_depth"] = df["dependency_depth"].clip(lower=1)
    df["branching_factor"] = df["branching_factor"].clip(lower=1.0)
    df["observability_gap"] = df["observability_gap"].clip(lower=0.0, upper=1.0)

    df["read_write_ratio"] = df["num_write_tools"] / (df["num_read_tools"] + 1.0)
    df["safety_exposure"] = (
        0.35 * df["num_untrusted_sources"]
        + 0.40 * df["num_high_impact_sinks"]
        + 0.25 * np.log1p(df["source_sink_paths"])
        + 0.35 * df["irreversible_actions"]
        - 0.20 * df["has_confirmation"]
    ).clip(lower=0.0)
    df["tool_dependency_load"] = df["num_tools"] * np.log1p(df["dependency_depth"])
    df["state_burden"] = df["memory_items"] + df["num_constraints"] + 2.0 * df["requires_long_context"]
    df["search_burden"] = df["branching_factor"] * np.log1p(df["min_required_steps"])

    keep = META_COLS + [c for c in NUMERIC_FEATURES if c in df.columns]
    return df[keep].copy()


def feature_provenance(tasks: pd.DataFrame) -> pd.DataFrame:
    """Label the code path that supplies each numeric feature cell.

    This is a software-provenance audit, not a human validity assessment.
    ``benchmark_adapter`` means that the benchmark-specific adapter supplied
    the value before the generic feature completer ran. It does not imply that
    the value is an official gold annotation.
    """
    missing_meta = [column for column in META_COLS if column not in tasks]
    if missing_meta:
        raise ValueError(f"Missing required task columns: {missing_meta}")

    provenance = tasks[META_COLS].copy()
    for feature in NUMERIC_FEATURES:
        if feature in DERIVED_FEATURES:
            provenance[feature] = "deterministic_derived"
            continue

        if feature in tasks:
            provided = tasks[feature].notna()
            provenance[feature] = np.where(
                provided,
                "benchmark_adapter",
                "adapter_missing_to_zero",
            )
            continue

        if feature in TEXT_FALLBACK_FEATURES:
            source = "generic_text_parser"
        elif feature in DETERMINISTIC_FALLBACK_FEATURES:
            source = "generic_deterministic_fallback"
        elif feature in FIXED_DEFAULT_FEATURES:
            source = "fixed_default"
        else:
            raise AssertionError(f"No provenance rule for feature: {feature}")
        provenance[feature] = source
    return provenance


def feature_matrix(features: pd.DataFrame, extra_exclude: Iterable[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    exclude = set(extra_exclude or [])
    cols = [c for c in NUMERIC_FEATURES if c in features.columns and c not in exclude]
    x = features[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return x, cols
