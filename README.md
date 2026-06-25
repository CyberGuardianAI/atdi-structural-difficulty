<!-- =====================================================
 ATDI README — Beyond Leaderboards
 Structural Difficulty Diagnostics for LLM-Agent Benchmarks
====================================================== -->

<p align="center">
  <img src="assets/logo.png" alt="ATDI logo" width="300">
</p>

<p align="center">
  <b>ATDI — How Much of LLM-Agent Difficulty Is Visible in Static Task Structure?</b><br>
  <i>A measurement study across seven agent benchmarks · three dense axes · Beyond Leaderboards</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green?style=flat-square">
  <img alt="Type" src="https://img.shields.io/badge/Type-Measurement%20Study%20%2F%20Benchmark%20Audit-7c3aed?style=flat-square">
  <img alt="Compute" src="https://img.shields.io/badge/Compute-CPU--only-success?style=flat-square">
  <img alt="Models" src="https://img.shields.io/badge/Models%20run-0%20(public%20outcomes)-informational?style=flat-square">
  <img alt="Review" src="https://img.shields.io/badge/Status-Anonymous%20review-lightgrey?style=flat-square">
</p>

<p align="center">
  <img alt="Dense axes" src="https://img.shields.io/badge/Dense%20axes-3%20(code%20%7C%20tool--safety%20%7C%20terminal%2FOS)-1b4a6b?style=flat-square">
  <img alt="Benchmarks" src="https://img.shields.io/badge/Benchmarks-SWE--bench%20%7C%20AgentDojo%20%7C%20Terminal--Bench%20%7C%20WebArena%20%7C%20VWA%20%7C%20WorkArena%20%7C%20AssistantBench%20%7C%20MiniWoB-0b7285?style=flat-square">
  <img alt="Outcomes" src="https://img.shields.io/badge/Outcome%20rows-100%2C807%20%2B%20web%20matrix-c2410c?style=flat-square">
  <img alt="Seed" src="https://img.shields.io/badge/Seed-20260519-blue?style=flat-square">
</p>

---

## Overview

**ATDI** (Agent Task Difficulty Index) is a transparent, model-independent
**structural diagnostic** for LLM-agent benchmarks. This repository contains the
full instrument, experiment suite, public outcome matrices, and every result CSV
behind a measurement study that asks one question:

> **Can the difficulty of an agent task be read off its static structure**
> — instruction length, tool affordances, dependency depth, search/memory load,
> safety exposure — **before any model is run?**

We model observed task difficulty as `rᵢ = f(xᵢ) + εᵢ`, where `f(xᵢ)` is the
*intrinsic structural* difficulty ATDI estimates from task metadata alone and
`εᵢ` captures execution- and perception-dependent difficulty that static text
cannot see. We then test ATDI honestly against text, single-scalar, supervised,
and IRT/anchor baselines on **three sources of public outcomes**.

**Short answer:** only a little, and benchmark-specifically. Static structure has
a **low ceiling**, is **largely redundant with task text** (it helps only on
code), the apparent signal on a safety benchmark is an **attack-text artifact**,
and structure-aware subsets **do not beat random or IRT/anchor** compression.
What survives is a weak-but-robust, externally-validated difficulty signal and a
useful **model-free auditing** role.

<p align="center">
  <img src="assets/architecture.png" alt="ATDI framework: canonicalization → structural feature extraction & scoring → diagnostic uses" width="960">
</p>

<p align="center">
  <img src="assets/headline.png" alt="Hard-task AUROC with bootstrap 95% CIs per dense axis" width="900"><br>
  <sub><b>Headline:</b> hard-task AUROC with bootstrap 95% CIs. Structure separates from chance only where difficulty is intrinsic (code, tool-safety, workflow); on the dense <b>terminal/OS</b> axis, web navigation and perception the ATDI interval overlaps random.</sub>
</p>

---

## ✨ Highlights

- 🧊 **No model was run for this study** — all outcomes come from public releases.
- 🧪 **Three dense axes + a web matrix:** SWE-bench Verified (134 runs),
  AgentDojo (71 runs), and **Terminal-Bench 2.0** (89×73, terminal/OS) as dense
  axes, plus an expert-labelled multi-model **web** matrix (WebArena,
  VisualWebArena, WorkArena, AssistantBench) from AgentRewardBench.
- 🖥️ **Terminal-Bench 2.0 independently confirms the finding** on a brand-new,
  dense, terminal/OS axis: structural ceiling cv-R² = −0.07, ATDI at chance
  (0.58, 95% CI [0.44, 0.72]), monotonicity absent (ρ̄ = −0.07).
- 📐 **Fully specified instrument:** robust 5/95 feature scaling, 19 features in
  6 groups, transparent weights, fixed difficulty strata.
- 🔁 **Reproducible on CPU** with a fixed seed; every table/figure number is
  backed by a CSV in [`results/`](results/).
- 🧭 **Honest, consequential findings** with external validation and bootstrap CIs.

---

## 🔭 What ATDI is for

| Stage | What it does |
|---|---|
| **I. Canonicalization** | Turns six heterogeneous benchmarks into canonical task tables; de-duplicates templated suites (22,420 → 13,790 canonical tasks). |
| **II. Feature extraction & scoring** | 19 structural features → robust 5/95 min–max scaling → weighted index `s = 100·Σwⱼz̃ⱼ / Σwⱼ` → difficulty strata. |
| **III. Diagnostic uses** | (a) benchmark audit, (b) outcome validation where labels exist, (c) structure-aware subset design. |

---

## 📊 Key results (each row → a CSV in `results/`)

| Finding | Number | File |
|---|---|---|
| **Structural ceiling** is low | supervised cv-R² ≈ 0 outside the safety benchmark | `results/revision/A_prediction_within_benchmark.csv` |
| Structure is **redundant with text** | adds only on SWE-bench code (+0.10 AUROC); ≤0.01 elsewhere | `results/revision/F1_incremental_value.csv` |
| Fixed index loses to a **single scalar** | SWE 0.640 < 0.662, AgentDojo 0.729 < 0.768 | `results/revision/B_weight_ablation.csv` |
| Safety signal = **attack-text artifact** | AUROC 0.916 → 0.744 when payload removed | `results/revision/A_agentdojo_payload_strip.csv` |
| **Capability monotonicity** (regime-dependent) | ρ̄ ≈ 0.16, 94–98% of 205 code/safety runs; **absent on terminal** (ρ̄ = −0.07) | `results/revision/B_capability_monotonicity_summary.csv`, `TB_capability_monotonicity_summary.csv` |
| **Terminal-Bench 2.0** (third dense axis) | dense 89×73; ceiling cv-R² = −0.07; ATDI 0.58 [.44,.72] (at chance) | `results/revision/TB_*.csv` |
| External validity — **human ratings** | ATDI vs human difficulty ρ = 0.267 (p = 0.007) | `results/revision/D_human_difficulty_validation.csv` |
| External validity — **gold patch** | gold↔failure ρ = 0.40; ATDI↔gold ρ = 0.16–0.18 | `results/revision/swebench_goldpatch_correlations.csv` |
| Web: works on **workflows**, fails on **web-nav** | WorkArena ATDI 0.788; WebArena 0.525 (chance) | `results/revision/D_web_prediction.csv` |
| Subsets **don't beat random** | no ATDI variant p < .05 at any budget | `results/revision/C_subset_significance.csv` |
| **Bootstrap 95% CIs** | WebArena/VWA overlap chance; WorkArena/SWE don't | `results/revision/bootstrap_auroc_ci.csv` |
| **Threshold-robust** | stable within ±0.02 (median/tertile/quartile) | `results/revision/F4_threshold_sensitivity.csv` |
| De-duplication is **not cosmetic** | one benchmark 19,915 → 11,285 unique | `results/revision/E_workarena_dedup.csv` |

---

## 📁 Repository layout

```text
ATDI/
├── assets/                 # logo, architecture figure, headline figure (README)
├── src/atdi/               # the ATDI instrument
│   ├── features.py         # 19 structural features (6 groups)
│   ├── difficulty.py       # robust scaling, weights, ATDI score + strata
│   ├── prediction.py       # outcome prediction / baselines
│   ├── subset.py           # subset selection + rank-fidelity metrics
│   ├── diagnostics.py      # benchmark audit utilities
│   └── datasets/           # canonicalizers per benchmark
├── experiments/            # 00–20 numbered, runnable scripts
│   ├── 11_revision_experiments.py   # deconfounding, ablation, monotonicity, subset, dedup
│   ├── 12_fetch_web_outcomes.py     # build the web matrix (AgentRewardBench)
│   ├── 13_web_experiments.py        # web prediction + monotonicity
│   ├── 15_swebench_goldpatch.py     # gold-patch external validation
│   ├── 16_bootstrap_ci.py           # bootstrap AUROC CIs
│   ├── 17_followups.py              # incremental value / threshold / importance
│   ├── 18_fetch_terminalbench.py    # build the dense Terminal-Bench 2.0 matrix (89×73)
│   ├── 19_terminalbench_experiments.py  # full suite on the terminal/OS axis -> TB_*.csv
│   └── 20_make_tb_figures.py        # monotonicity + subset figures incl. Terminal-Bench
├── scripts/                # shell runbooks (smoke, full structural, outcomes)
├── configs/                # run configuration
├── data/full/              # public outcome matrices + web matrix + terminalbench/
├── results/                # every output CSV behind the tables/figures (incl. TB_*.csv)
├── figures/                # generated figures
├── docs/                   # runbooks and schema notes
├── templates/              # data templates
├── pyproject.toml
├── requirements.txt
└── README.md
```

> **Not included** (by design): the LaTeX paper sources, the local Python
> virtual environment (`.venv/`), and vendored third-party repositories
> (`external/`, ~850 MB — each governed by its own upstream license).

---

## ⚙️ Installation

Requirements: **Python 3.11+**, `pip`, any terminal.

```bash
git clone <YOUR_REPOSITORY_URL> ATDI
cd ATDI

python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
export PYTHONPATH=src              # Windows: set PYTHONPATH=src
```

## 🚀 Five-minute quickstart (CPU, no API key)

The analysis scripts run **offline** — the public outcome matrices are already
in [`data/`](data/).

```bash
# 1) Core revision study: deconfounding, weight ablation, capability
#    monotonicity, per-benchmark subset rigor, WorkArena de-duplication
python experiments/11_revision_experiments.py        # -> results/revision/{A_,B_,C_,E_}*.csv

# 2) Web generalization (prediction + monotonicity on the web matrix)
python experiments/13_web_experiments.py             # -> results/revision/D_web_*.csv

# 3) Follow-ups: incremental value over text, threshold sensitivity, importance
python experiments/17_followups.py                   # -> results/revision/F1/F4/F5_*.csv

# 4) Confidence intervals + external validations
python experiments/16_bootstrap_ci.py                # -> results/revision/bootstrap_auroc_ci.csv
python experiments/15_swebench_goldpatch.py          # -> gold-patch validation (network)

# 5) Third DENSE axis — Terminal-Bench 2.0 (terminal/OS)
python experiments/18_fetch_terminalbench.py         # build 89x73 matrix (network, HF)
python experiments/19_terminalbench_experiments.py   # -> results/revision/TB_*.csv

# 6) Regenerate figures (incl. Terminal-Bench)
python experiments/14_make_figures.py                # headline predictivity
python experiments/20_make_tb_figures.py             # monotonicity + subset (3 dense axes)
```

Scripts `12` and `15` fetch public data from the HuggingFace Hub; their outputs
are already committed, so steps 1–4 work without network. Seed `20260519`
throughout.

> Tip: `scripts/run_full_structural.sh` and `scripts/run_smoke_test.sh` wrap the
> end-to-end structural pipeline; see [`docs/`](docs/) for runbooks.

---

## 🧱 The ATDI instrument in one screen

```text
feature scaling (robust, per feature j):   z̃ᵢⱼ = clip( (xᵢⱼ − ℓⱼ) / (uⱼ − ℓⱼ), 0, 1 )   # ℓ,u = 5th/95th pct
difficulty score:                          sᵢ = 100 · ( Σⱼ wⱼ z̃ᵢⱼ ) / ( Σⱼ wⱼ )           # sᵢ ∈ [0,100]
strata:                                    easy 0–35 · medium 35–55 · hard 55–75 · extreme 75–100
```

Six feature groups (19 features total): *instruction complexity, tool-use
complexity, dependency burden, memory/search burden, observability gap, safety
exposure*. Exact features and weights are in
[`src/atdi/difficulty.py`](src/atdi/difficulty.py) and
[`src/atdi/features.py`](src/atdi/features.py). **No outcome labels are used to
compute ATDI.**

---

## 🗃️ Data provenance

All labels are from public releases; we ran no models.

| Source | Used for |
|---|---|
| **SWE-bench Verified** (public submissions + gold patches) | dense code outcomes, gold-patch validation |
| **AgentDojo v1.1.2** | dense tool-use / injection outcomes |
| **Terminal-Bench 2.0** (`harborframework/terminal-bench-2.0` + leaderboard) | dense terminal/OS outcomes (89×73) |
| **AgentRewardBench** | web per-task multi-model outcomes + human difficulty ratings |
| WebArena · VisualWebArena · WorkArena · AssistantBench · MiniWoB | structural canonicalization |

---

## 📜 Citation

```bibtex
@misc{atdi2026,
  title        = {Beyond Leaderboards: How Much of LLM-Agent Difficulty Is
                  Visible in Static Task Structure?},
  author       = {Anonymous Authors},
  year         = {2026},
  howpublished = {Anonymous repository for double-blind review},
  note         = {Structural difficulty diagnostics, public-outcome validation,
                  and subset-design analysis for LLM-agent benchmarks}
}
```

---

## 📄 License

Code is released under the **MIT License** (see [`LICENSE`](LICENSE)). Datasets
under `data/` are derived from their original public releases and remain governed
by their respective upstream licenses.
