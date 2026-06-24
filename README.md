# ATDI Full Benchmark Suite

Code release for full-data structural diagnostics, outcome-label baselines, and subset-selection comparisons for LLM-agent benchmarks.

See `README_CN.md`, `docs/FULL_DATA_RUNBOOK_CN.md`, and `docs/COMPARISON_METHODS_CN.md` for detailed local commands.

## Smoke test

```bash
pip install -e .
python experiments/00_smoke_test.py
```

## Full structural pipeline

```bash
bash scripts/run_full_structural.sh
```

## SWE-bench outcome baselines

```bash
git clone https://github.com/SWE-bench/experiments external/swebench-experiments
bash scripts/run_swebench_outcomes.sh
```
