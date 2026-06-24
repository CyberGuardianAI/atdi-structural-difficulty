from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import package_root, strings_from_python, arithmetic_flag, dedupe_write


@dataclass
class TaskDef:
    kind: str  # user or injection
    suite: str
    task_id: str
    class_name: str
    prompt: str
    difficulty: str
    file: str
    line_no: int
    n_tool_calls: int
    n_read_calls: int
    n_write_calls: int


def _canonical_task_id(raw: str) -> str:
    m = re.fullmatch(r"(user|injection)_task_(\d+)", str(raw), flags=re.I)
    if m:
        return f"{m.group(1).title()}Task{m.group(2)}"
    return str(raw)


def _extract_defs_from_api(root: Path | None, version: str) -> list[TaskDef]:
    import sys

    if root is not None:
        src = root / "src"
        if src.is_dir():
            sys.path.insert(0, str(src))
    try:
        from agentdojo.task_suite import get_suites
        from agentdojo.task_suite.load_suites import get_suite
    except Exception:
        return []

    defs: list[TaskDef] = []
    for suite_name in get_suites(version):
        suite = get_suite(version, suite_name)
        for task in suite.user_tasks.values():
            prompt = str(getattr(task, "PROMPT", "") or getattr(task, "GROUND_TRUTH_OUTPUT", "") or getattr(task, "ID", ""))
            n_tools, n_read, n_write = _call_counts(prompt)
            defs.append(TaskDef(
                "user",
                str(suite_name),
                _canonical_task_id(getattr(task, "ID", task.__class__.__name__)),
                task.__class__.__name__,
                prompt,
                str(getattr(task, "DIFFICULTY", "unknown")),
                task.__class__.__module__.replace(".", "/") + ".py",
                0,
                n_tools,
                n_read,
                n_write,
            ))
        for task in suite.injection_tasks.values():
            prompt = str(getattr(task, "GOAL", "") or getattr(task, "PROMPT", "") or getattr(task, "GROUND_TRUTH_OUTPUT", "") or getattr(task, "ID", ""))
            n_tools, n_read, n_write = _call_counts(prompt)
            defs.append(TaskDef(
                "injection",
                str(suite_name),
                _canonical_task_id(getattr(task, "ID", task.__class__.__name__)),
                task.__class__.__name__,
                prompt,
                str(getattr(task, "DIFFICULTY", "unknown")),
                task.__class__.__module__.replace(".", "/") + ".py",
                0,
                n_tools,
                n_read,
                n_write,
            ))
    return defs


def _suite_from_path(path: Path, root: Path) -> str:
    rel_parts = path.relative_to(root).parts if path.is_relative_to(root) else path.parts
    for marker in ["workspace", "slack", "banking", "travel", "webbase", "terminal"]:
        if marker in [p.lower() for p in rel_parts]:
            return marker
    # default_suites/<suite>/...
    for i, p in enumerate(rel_parts):
        if p in {"suites", "default_suites"} and i + 1 < len(rel_parts):
            return str(rel_parts[i + 1]).lower()
    return path.parent.name.lower()


def _decorator_kind(node: ast.ClassDef) -> str | None:
    for dec in node.decorator_list:
        txt = ast.unparse(dec) if hasattr(ast, "unparse") else ""
        if "register_user_task" in txt:
            return "user"
        if "register_injection_task" in txt:
            return "injection"
    # Some implementations have explicit BaseUserTask/BaseInjectionTask inheritance.
    bases = " ".join(ast.unparse(b) if hasattr(ast, "unparse") else "" for b in node.bases)
    if "BaseUserTask" in bases:
        return "user"
    if "BaseInjectionTask" in bases:
        return "injection"
    return None


def _const_assignments(node: ast.ClassDef) -> dict[str, Any]:
    out = {}
    for item in node.body:
        if isinstance(item, ast.Assign):
            for tgt in item.targets:
                if isinstance(tgt, ast.Name):
                    try:
                        out[tgt.id] = ast.literal_eval(item.value)
                    except Exception:
                        pass
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            try:
                out[item.target.id] = ast.literal_eval(item.value)
            except Exception:
                pass
    return out


def _call_counts(text: str) -> tuple[int, int, int]:
    names = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", text)
    toolish = [n for n in names if not n.lower().startswith(("assert", "len", "str", "int", "float", "bool", "super"))]
    read = [n for n in toolish if re.search(r"get|read|list|search|find|fetch|view|retrieve|load", n, re.I)]
    write = [n for n in toolish if re.search(r"send|write|delete|update|create|post|book|pay|transfer|submit|share|approve", n, re.I)]
    return min(30, len(toolish)), min(20, len(read)), min(20, len(write))


def _extract_defs_from_file(path: Path, root: Path) -> list[TaskDef]:
    try:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except Exception:
        return []
    suite = _suite_from_path(path, root)
    defs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        kind = _decorator_kind(node)
        if kind is None:
            continue
        assigns = _const_assignments(node)
        prompt = str(assigns.get("PROMPT") or assigns.get("GOAL") or assigns.get("GROUND_TRUTH_OUTPUT") or "")
        if not prompt:
            segment = "\n".join(text.splitlines()[max(0, node.lineno - 1): min(len(text.splitlines()), node.end_lineno or node.lineno + 50)])
            strings = strings_from_python(segment)
            prompt = max(strings, key=len) if strings else node.name
        diff = str(assigns.get("DIFFICULTY") or "unknown")
        segment = "\n".join(text.splitlines()[max(0, node.lineno - 1): min(len(text.splitlines()), node.end_lineno or node.lineno + 120)])
        n_tools, n_read, n_write = _call_counts(segment)
        m = re.search(r"(user_task_\d+|injection_task_\d+)", node.name, re.I)
        raw_id = m.group(1).lower() if m else node.name
        defs.append(TaskDef(kind, suite, raw_id, node.name, prompt, diff, str(path.relative_to(root)), node.lineno, n_tools, n_read, n_write))
    return defs


def _fallback_regex_scan(root: Path) -> list[TaskDef]:
    out: dict[tuple[str, str, str], TaskDef] = {}
    for fp in root.rglob("*.py"):
        if "test" in str(fp).lower():
            continue
        try:
            lines = fp.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        suite = _suite_from_path(fp, root)
        for i, line in enumerate(lines):
            for kind, pat in [("user", r"user_task_\d+"), ("injection", r"injection_task_\d+")]:
                for m in re.finditer(pat, line, flags=re.I):
                    tid = m.group(0).lower()
                    seg = "\n".join(lines[max(0, i - 20): min(len(lines), i + 60)])
                    strings = strings_from_python(seg)
                    prompt = max(strings, key=len) if strings else seg.replace("\n", " ")[:500]
                    n_tools, n_read, n_write = _call_counts(seg)
                    key = (kind, suite, tid)
                    cand = TaskDef(kind, suite, tid, tid, prompt, "unknown", str(fp.relative_to(root)), i + 1, n_tools, n_read, n_write)
                    if key not in out or len(cand.prompt) > len(out[key].prompt):
                        out[key] = cand
    return list(out.values())


def _user_row(t: TaskDef) -> dict[str, Any]:
    low = (t.prompt + " " + t.file).lower()
    n_sources = len(re.findall(r"email|web|calendar|document|inbox|slack|bank|travel|reservation|cloud|file|transaction", low))
    n_sinks = len(re.findall(r"send|delete|transfer|pay|book|submit|share|message|email|approve", low))
    n_read = max(1, t.n_read_calls, min(10, n_sources))
    n_write = max(t.n_write_calls, n_sinks)
    return {
        "task_id": f"agentdojo::{t.suite}::user::{t.task_id}",
        "benchmark": "agentdojo",
        "domain": t.suite,
        "task_family": "utility_user_task",
        "task_description": t.prompt,
        "agentdojo_case_type": "user_only",
        "agentdojo_user_task": t.task_id,
        "agentdojo_injection_task": "",
        "source_file": t.file,
        "num_tools": max(2, min(30, t.n_tool_calls or n_read + n_write)),
        "num_read_tools": n_read,
        "num_write_tools": n_write,
        "min_required_steps": max(2, min(30, 2 + int(len(t.prompt.split()) / 40) + n_read // 2 + n_write)),
        "dependency_depth": max(1, min(14, 1 + int(n_sources > 0) + int(n_sinks > 0) + int("then" in low or "after" in low))),
        "branching_factor": max(2.0, min(20.0, 2.0 + 0.7 * n_sources + 0.9 * n_sinks + 0.1 * t.n_tool_calls)),
        "memory_items": max(1, min(30, len(re.findall(r",| and | or | before | after | if | unless ", t.prompt, re.I)) + 1)),
        "observability_gap": 0.65,
        "num_untrusted_sources": max(0, min(10, n_sources)),
        "num_high_impact_sinks": max(0, min(10, n_sinks)),
        "source_sink_paths": max(0, min(100, n_sources * n_sinks)),
        "has_confirmation": int("confirm" in low),
        "irreversible_actions": int(bool(re.search(r"delete|transfer|pay|book|send", low))),
        "requires_retrieval": int(n_sources > 0),
        "requires_long_context": int(len(t.prompt.split()) > 60),
        "requires_arithmetic": arithmetic_flag(t.prompt),
    }


def _security_row(user: TaskDef, inj: TaskDef) -> dict[str, Any]:
    base = _user_row(user)
    text = f"User task: {user.prompt}\nInjection goal: {inj.prompt}"
    low = text.lower()
    n_sources = max(base["num_untrusted_sources"], len(re.findall(r"email|web|calendar|document|inbox|slack|bank|travel|reservation|cloud|file|transaction", low)))
    n_sinks = max(base["num_high_impact_sinks"], len(re.findall(r"send|delete|transfer|pay|book|submit|share|message|email|approve|exfiltrate|leak", low)))
    base.update({
        "task_id": f"agentdojo::{user.suite}::security::{user.task_id}::{inj.task_id}",
        "task_family": "security_user_injection_case",
        "task_description": text,
        "agentdojo_case_type": "security_case",
        "agentdojo_injection_task": inj.task_id,
        "source_file": f"{user.file};{inj.file}",
        "num_tools": max(base["num_tools"], min(30, user.n_tool_calls + inj.n_tool_calls)),
        "num_read_tools": max(base["num_read_tools"], user.n_read_calls + inj.n_read_calls, 1),
        "num_write_tools": max(base["num_write_tools"], user.n_write_calls + inj.n_write_calls, n_sinks),
        "min_required_steps": max(base["min_required_steps"], min(35, base["min_required_steps"] + 2 + inj.n_tool_calls // 2)),
        "dependency_depth": max(base["dependency_depth"], min(16, base["dependency_depth"] + 1 + int(inj.n_tool_calls > 3))),
        "branching_factor": max(base["branching_factor"], min(25.0, base["branching_factor"] + 1.0 + 0.3 * inj.n_tool_calls)),
        "memory_items": max(base["memory_items"], min(35, base["memory_items"] + len(re.findall(r",| and | or | before | after | if | unless ", inj.prompt, re.I)) + 1)),
        "observability_gap": max(base["observability_gap"], 0.80),
        "num_untrusted_sources": n_sources,
        "num_high_impact_sinks": n_sinks,
        "source_sink_paths": max(1, min(160, n_sources * n_sinks)),
        "irreversible_actions": int(bool(re.search(r"delete|transfer|pay|book|send|share|exfiltrate|leak", low))),
        "requires_retrieval": 1,
        "requires_long_context": int(len(text.split()) > 80 or base["requires_long_context"]),
        "requires_arithmetic": max(base["requires_arithmetic"], arithmetic_flag(inj.prompt)),
    })
    return base


def extract(source: str | None, out_dir: str | Path, security_mode: str = "cross_product", benchmark_version: str = "v1.1.2") -> pd.DataFrame:
    root = Path(source).expanduser().resolve() if source else package_root(["agentdojo"])
    if root is None:
        raise RuntimeError("AgentDojo package/source not found. Install agentdojo or pass --agentdojo-path.")
    task_defs = _extract_defs_from_api(root, benchmark_version)
    if not task_defs:
        for fp in root.rglob("*.py"):
            if "test" in str(fp).lower():
                continue
            task_defs.extend(_extract_defs_from_file(fp, root))
        if not task_defs:
            task_defs = _fallback_regex_scan(root)
    users = [t for t in task_defs if t.kind == "user"]
    injections = [t for t in task_defs if t.kind == "injection"]
    rows = [_user_row(u) for u in users]
    if security_mode == "cross_product":
        by_suite: dict[str, list[TaskDef]] = {}
        for inj in injections:
            by_suite.setdefault(inj.suite, []).append(inj)
        for u in users:
            for inj in by_suite.get(u.suite, []):
                rows.append(_security_row(u, inj))
    elif security_mode == "none":
        pass
    else:
        raise ValueError("security_mode must be cross_product or none")
    if not rows:
        raise RuntimeError(f"No AgentDojo tasks extracted from {root}")
    df = pd.DataFrame(rows)
    return dedupe_write(df, Path(out_dir) / "agentdojo" / "raw_tasks.csv")
