<p align="center">
  <img src="assets/logo.png" alt="ATDI logo" width="270">
</p>

<h1 align="center">Intrinsic or Emergent? Measuring the Explanatory Limits of Static Task Structure in LLM-Agent Benchmarks</h1>

<p align="center">
  Tian Zhang · Yiwei Xu · Juan Wang · Keyan Guo · Jinlin Fan · Bowen Xiao · Xiaoyang Xu · Dandan Ling · Hongxin Hu
</p>

<p align="center">
  <a href="https://github.com/CyberGuardianAI/atdi-structural-difficulty"><img alt="Code on GitHub" src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github"></a>
  <img alt="AAAI 2027 camera-ready" src="https://img.shields.io/badge/AAAI%202027-Camera--ready-255fb5?style=flat-square">
  <img alt="Seven canonical benchmark snapshots" src="https://img.shields.io/badge/Benchmarks-7%20canonical-16816f?style=flat-square">
  <img alt="CPU reproducibility" src="https://img.shields.io/badge/Replay-CPU-7242a8?style=flat-square">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/Code%20license-MIT-green?style=flat-square"></a>
</p>

<p align="center"><a href="assets/technical_supplement.pdf">Technical Supplement PDF</a> · <a href="README_CN.md">中文说明</a> · <a href="assets/architecture.pdf">Architecture PDF</a> · <a href="#reproduction">Reproduction</a></p>

## Abstract

How much of an LLM agent's task-level failure variation can we recover from the task specification before execution? We formulate this question as the **Difficulty Attribution Problem**. The **Agent Task Difficulty Index (ATDI)** maps canonical tasks to a fixed 23-field representation. Nested cross-validation measures recoverability within each representation, learner family, and run cohort. Repeat-run noise ceilings characterize the variation available for prediction.

Across **13,879 canonical tasks** in seven benchmark snapshots and **102,109 observed task–run outcomes** (including validation-only VisualWebArena), group-held-out structural R² is **0.461** on AgentDojo, **−0.041** on SWE-bench Verified, and **−0.035** on Terminal-Bench 2.0. AgentDojo's structural R² falls to **0.047** after payload removal. Its cohort-adjusted Rasch target yields **0.332** under group holdout. An 88-task extraction audit measures agreement, and matched subset comparisons measure leaderboard fidelity.

**Index terms** · LLM agents, benchmark auditing, task structure, difficulty attribution, reproducibility

## Architecture

<p align="center">
  <a href="assets/architecture.pdf"><img src="assets/architecture.png" alt="Difficulty Attribution Framework for LLM-Agent Benchmarks" width="960"></a>
</p>

<p align="center"><em>Canonical task specifications feed the fixed structural representation and ATDI. Observed outcomes support recoverability estimates, run-count noise ceilings, and cohort and construction analyses.</em></p>

## Method

1. **Canonicalize each benchmark.** Resolve raw configurations to the task identities used for analysis. Track field provenance through benchmark adapters, shared parsing rules, and derived features.
2. **Profile static task structure.** Measure six feature groups covering instructions, tool use, dependencies, memory and search, observability, and safety exposure. Robust scaling and fixed weights produce ATDI scores and four reporting strata.
3. **Measure recoverability.** Fit structural, text, and combined models in nested cross-validation. Hold out repositories, base user tasks within suites, or task categories for the three primary comparisons. Use repeat-run variation to estimate the noise ceiling.
4. **Audit measurement sensitivity.** Audit task-side input provenance, compare AgentDojo construction and run cohorts, fit Rasch difficulty targets, resolve VisualWebArena task identities, and score independent field reviews and matched subset selections.

## Camera-ready results

| Scope | Tasks or records | Observed outcomes | Primary split | Structural R² | Noise ceiling |
|---|---:|---:|---|---:|---:|
| SWE-bench Verified | 500 | 67,000 | Repository-held-out | −0.041 | 0.989 |
| AgentDojo | 726 | 27,578 | Suite × base user task held out | 0.461 | 0.935 |
| Terminal-Bench 2.0 | 89 | 6,229 | Task category held out | −0.035 | 0.973 |

[Headline estimates and 95% bootstrap intervals](results/dtdi_reviewer_20261201/headline_bootstrap_intervals.csv) · [Noise estimates and run counts](results/dtdi_reviewer_20261201/noise_ceiling.csv)

<p align="center">
  <a href="assets/fig_boundary_camera_ready.pdf"><img src="assets/headline.png" alt="Recoverability, noise ceilings, and directional associations" width="430"></a>
</p>

- **Web validation.** The four web slices serve as sparse validation slices. VisualWebArena's 200 configuration records map to 100 official tasks and 74 templates. [Identity audit and sensitivity](results/dtdi_reviewer_20261201/vwa_sensitivity.csv)
- **Construction and cohort.** AgentDojo's grouped analysis compares payload-stripped features, utility and security subsets, overlapping run cohorts, and Rasch targets. [Nested metrics](results/dtdi_reviewer_20261201/nested_metrics.csv) · [Run cohorts](results/dtdi_reviewer_20261201/agentdojo_cohorts.json)
- **Extraction audit.** For 88 sampled tasks, quadratic-weighted Cohen's κ ranges from **0.682 to 0.904** across four fields. Reviewer B abstains on at least one field in **10/88 tasks (11.4%)**. [Agreement by field and benchmark](results/dtdi_human_camera_ready_20261204/agreement.csv) · [Abstention counts](results/dtdi_human_camera_ready_20261204/abstention_by_field.csv)
- **Subset fidelity.** The matched-seed comparisons place ATDI stratification and uniform random selection on the same task and outcome panels. [Subset results](results/dtdi_reviewer_20261201/P0_subset_primary_atdi_stratified.csv)
- **Frozen encoder.** The frozen E5 encoder control supplies semantic-reference estimates for five benchmark scopes. [Semantic-reference comparison](results/supplemental_group_semantic_irt/random_vs_group_comparison.csv)

## Repository layout

| Path | Contents |
|---|---|
| [`assets/`](assets/) | Camera-ready figures and the technical supplement |
| [`src/atdi/`](src/atdi/) | Structural extraction, scoring, nested validation, Rasch fitting, and subset evaluation |
| [`data/full/`](data/full/) | Benchmark task snapshots and public task–run outcomes |
| [`data/canonical_v3/`](data/canonical_v3/) | Canonical task identities, features, and registry audit |
| [`results/dtdi_reviewer_20261201/`](results/dtdi_reviewer_20261201/) | Metrics, fold-level predictions, noise ceilings, field provenance, and sensitivity analyses |
| [`results/dtdi_human_camera_ready_20261204/`](results/dtdi_human_camera_ready_20261204/) | Released aggregate agreement and abstention tables |
| [`LICENSES.md`](LICENSES.md) | Source code license and benchmark provenance |

## Reproduction

The core workflow runs on Python 3.11 and uses the committed benchmark snapshots and outcome matrices.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dtdi.txt
export PYTHONPATH="$PWD/src"

# Replay the core analyses from the benchmark snapshots.
python experiments/120_run_dtdi_reviewer.py --out-dir results/reproduced

# Recompute the headline intervals from the replayed predictions.
python experiments/124_headline_bootstrap.py --results results/reproduced

# Render Figures 2–4 with pdfLaTeX and mathptmx available.
python experiments/125_camera_ready_figures.py --results results/reproduced --out results/reproduced/figures

# Verify the released predictions, group isolation, and audit-table denominators.
python experiments/123_verify_dtdi_reviewer.py \
  --results results/dtdi_reviewer_20261201 \
  --audit-aggregates results/dtdi_human_camera_ready_20261204
~~~

For Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and set `$env:PYTHONPATH = (Resolve-Path src).Path`.

| Script | Output |
|---|---|
| [`120_run_dtdi_reviewer.py`](experiments/120_run_dtdi_reviewer.py) | Canonical profiles, nested-CV predictions, repeat-run noise, cohort analyses, provenance, templates, and subset fidelity |
| [`121_score_dtdi_audit.py`](experiments/121_score_dtdi_audit.py) | Agreement and abstention metrics from two independent forms and the automatic reference generated by `120` |
| [`123_verify_dtdi_reviewer.py`](experiments/123_verify_dtdi_reviewer.py) | Out-of-fold metric checks, group isolation, identity checks, and aggregate denominators |
| [`124_headline_bootstrap.py`](experiments/124_headline_bootstrap.py) | Task and group bootstrap intervals from averaged out-of-fold predictions |
| [`125_camera_ready_figures.py`](experiments/125_camera_ready_figures.py) | Camera-ready profile, recoverability, and per-run monotonicity figures |

## Citation

~~~bibtex
@inproceedings{zhang2027intrinsic,
  title     = {Intrinsic or Emergent? Measuring the Explanatory Limits of Static Task Structure in LLM-Agent Benchmarks},
  author    = {Zhang, Tian and Xu, Yiwei and Wang, Juan and Guo, Keyan and Fan, Jinlin and Xiao, Bowen and Xu, Xiaoyang and Ling, Dandan and Hu, Hongxin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://github.com/CyberGuardianAI/atdi-structural-difficulty}
}
~~~
