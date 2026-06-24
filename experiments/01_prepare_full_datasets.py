#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.metadata as metadata
from pathlib import Path

from atdi.datasets import agentdojo, assistantbench, miniwob, swebench, webarena_verified, workarena
from atdi.io import write_json


def package_versions() -> dict[str, str]:
    pkgs = [
        "webarena-verified", "browsergym-miniwob", "browsergym-webarena-verified",
        "browsergym-workarena", "agentdojo", "swebench", "datasets", "gymnasium",
        "pandas", "numpy", "scikit-learn", "scipy",
    ]
    out = {}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = "NOT_INSTALLED"
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="Extract full task metadata snapshots for ATDI.")
    ap.add_argument("--datasets", default="webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob",
                    help="Comma-separated dataset names.")
    ap.add_argument("--out-dir", default="data/full")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--webarena-json", default=None, help="Path to webarena-verified.json or repo/package directory.")
    ap.add_argument("--webarena-path", default=None, help="Alias for --webarena-json when a directory is provided.")
    ap.add_argument("--extract-webarena-hard", action="store_true")
    ap.add_argument("--workarena-path", default=None, help="WorkArena package/source directory.")
    ap.add_argument("--agentdojo-path", default=None, help="AgentDojo source/package directory.")
    ap.add_argument("--agentdojo-security-mode", default="cross_product", choices=["cross_product", "none"])
    ap.add_argument("--agentdojo-version", default="v1.1.2", help="AgentDojo benchmark version for official suite extraction.")
    ap.add_argument("--swebench-dataset", default="SWE-bench/SWE-bench_Verified")
    ap.add_argument("--swebench-split", default="test")
    ap.add_argument("--assistantbench-dataset", default="AssistantBench/AssistantBench")
    ap.add_argument("--assistantbench-splits", default="validation,test")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
    extracted = {}
    failures = []
    for ds in requested:
        try:
            if ds == "webarena_verified":
                source = args.webarena_json or args.webarena_path
                extracted[ds] = webarena_verified.extract(source, out_dir)
                if args.extract_webarena_hard:
                    webarena_verified.extract_official_hard_subset(source, out_dir / ds / "official_hard_subset.csv")
            elif ds == "workarena":
                extracted[ds] = workarena.extract(args.workarena_path, out_dir)
            elif ds == "agentdojo":
                extracted[ds] = agentdojo.extract(
                    args.agentdojo_path,
                    out_dir,
                    security_mode=args.agentdojo_security_mode,
                    benchmark_version=args.agentdojo_version,
                )
            elif ds == "swebench_verified":
                extracted[ds] = swebench.extract(out_dir, dataset_name=args.swebench_dataset, split=args.swebench_split)
            elif ds == "assistantbench":
                splits = [s.strip() for s in args.assistantbench_splits.split(",") if s.strip()]
                extracted[ds] = assistantbench.extract(out_dir, dataset_name=args.assistantbench_dataset, splits=splits)
            elif ds == "miniwob":
                extracted[ds] = miniwob.extract(out_dir)
            else:
                raise ValueError(f"Unknown dataset: {ds}")
        except Exception as exc:
            msg = f"{ds}: {exc}"
            if args.continue_on_error:
                print("[FAIL]", msg)
                failures.append(msg)
            else:
                raise
    manifest = {
        "requested": requested,
        "extracted": {k: int(len(v)) for k, v in extracted.items()},
        "failures": failures,
        "package_versions": package_versions(),
    }
    write_json(manifest, out_dir / "data_manifest_prepare.json")
    print("\nManifest written to", out_dir / "data_manifest_prepare.json")


if __name__ == "__main__":
    main()
