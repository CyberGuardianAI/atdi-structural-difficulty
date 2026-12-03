#!/usr/bin/env python
"""December ATDI reviewer reruns. CPU only, with no model or network calls."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from atdi.clean_validation import nested_ridge, splits
from atdi.difficulty import add_atdi_with_scale, fit_robust_scale_params
from atdi.evaluation import exact_top_fraction_labels, safe_spearman, stable_seed
from atdi.features import NUMERIC_FEATURES, extract_structural_features, feature_provenance
from atdi.rasch import fit_rasch
from atdi.rebuttal import (bootstrap_noise_ceiling, jeffreys_binomial_noise_ceiling,
                           noise_ceiling_from_task_rates, task_rate_statistics)
from atdi.task_inputs import repair_known_answer_dependencies, swe_task_fields

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/full"
ARCHIVE = ROOT / "results/corrected_inputs_20261025"
DENSE = {"swebench": "swebench_verified", "agentdojo": "agentdojo", "terminalbench": "terminalbench"}
WEB = ("workarena", "webarena", "visualwebarena", "assistantbench")
SEEDS = (20261025, 20261026, 20261027)


def save(frame, out, name):
    frame.to_csv(out / name, index=False)


def load_inputs():
    canonical = pd.read_csv(ROOT / "data/canonical_v3/canonical_features_with_atdi.csv")
    raw = {name: pd.read_csv(FULL / name / "raw_tasks.csv")
           for name in canonical.benchmark.unique()}
    repaired = {name: repair_known_answer_dependencies(tasks) for name, tasks in raw.items()}
    for name in ("swebench_verified", "assistantbench"):
        clean = extract_structural_features(repaired[name]).set_index("task_id")
        matched = canonical.benchmark.eq(name)
        columns = ["task_description", *NUMERIC_FEATURES]
        canonical.loc[matched, columns] = clean.loc[canonical.loc[matched, "task_id"], columns].to_numpy()
    scale = fit_robust_scale_params(canonical)
    canonical = add_atdi_with_scale(canonical, scale)
    web_tasks = pd.read_csv(FULL / "web_arb/web_raw_tasks.csv")
    web_results = pd.read_csv(FULL / "web_arb/web_raw_results.csv")
    outcomes = {scope: pd.read_csv(FULL / name / "raw_results.csv") for scope, name in DENSE.items()}
    outcomes.update({scope: web_results[web_results.task_id.str.startswith(scope + "::")] for scope in WEB})
    features = {scope: canonical[canonical.benchmark.eq(name)].copy() for scope, name in DENSE.items()}
    features.update({scope: add_atdi_with_scale(extract_structural_features(web_tasks[web_tasks.benchmark.eq(scope)]), scale)
                     for scope in WEB})
    frames = {}
    for scope, cells in outcomes.items():
        if cells.duplicated(["task_id", "model"]).any() or not cells.success.between(0, 1).all():
            raise ValueError(f"Invalid observation cells in {scope}")
        rates = task_rate_statistics(cells)
        frame = features[scope].merge(rates, on="task_id", validate="one_to_one").sort_values("task_id").reset_index(drop=True)
        if len(frame) != cells.task_id.nunique():
            raise ValueError(f"Unmatched outcomes in {scope}")
        frames[scope] = frame
    return canonical, raw, repaired, web_tasks, scale, frames, outcomes


class Results:
    def __init__(self):
        self.metrics = []
        self.predictions = []
        self.selections = []

    def cv(self, study, frame, modality="structural", target="failure_rate", group=None):
        frame = frame.reset_index(drop=True)
        numeric = frame[NUMERIC_FEATURES].to_numpy(float)
        inputs = frame.task_description.to_numpy(str) if modality == "text" else numeric
        if modality == "combined":
            inputs = frame[["task_description", *NUMERIC_FEATURES]].to_numpy(object)
        y = frame[target].to_numpy(float)
        groups = frame[group].to_numpy(str) if group else None
        pred, choices, folds = nested_ridge(inputs, y, modality, groups, SEEDS)
        tags = dict(study=study, target_name=target, modality=modality,
                    split=group or "random", n_tasks=len(frame))
        pred = pred.merge(folds, on=["seed", "index"], validate="one_to_one")
        pred["task_id"] = pred["index"].map(frame.task_id)
        pred["group"] = pred["index"].map(frame[group]) if group else ""
        if group and pred.groupby(["seed", "group"]).outer_fold.nunique().max() != 1:
            raise AssertionError(f"Groups overlap in {study}")
        self.predictions.append(pred.assign(**tags))
        self.selections.append(choices.assign(**tags))
        p = pred.groupby("index").prediction.mean().to_numpy()
        hard, _ = exact_top_fraction_labels(y, frame.task_id)
        row = dict(**tags, n_groups=0 if groups is None else len(set(groups)), r2=r2_score(y, p),
                   rmse=float(np.sqrt(np.mean((y-p)**2))), spearman=safe_spearman(y, p),
                   auroc=roc_auc_score(hard, p))
        self.metrics.append(row)
        return row

    def write(self, out):
        save(pd.DataFrame(self.metrics), out, "nested_metrics.csv")
        save(pd.concat(self.predictions), out, "nested_predictions.csv.gz")
        save(pd.concat(self.selections), out, "inner_selections.csv.gz")


def noise_table(frames, outcomes, out):
    rows = []
    for scope, frame in frames.items():
        repeated = frame[frame.n_observed >= 2]
        estimate = noise_ceiling_from_task_rates(repeated)
        lo, hi = bootstrap_noise_ceiling(repeated, n_resamples=2000, seed=SEEDS[0])
        binary = frame.binary_outcomes.all()
        jeffreys = jeffreys_binomial_noise_ceiling(frame).r2_ceiling if binary else np.nan
        cells = outcomes[scope]
        rows.append(dict(scope=scope, n_tasks_total=len(frame), n_runs=cells.model.nunique(),
                         observed_cells=len(cells), n_observed_min=frame.n_observed.min(),
                         n_observed_max=frame.n_observed.max(), binary=bool(binary),
                         bootstrap_low=lo, bootstrap_high=hi, jeffreys_all_tasks=jeffreys,
                         table_ceiling=jeffreys if len(repeated) < len(frame) and binary else estimate.r2_ceiling,
                         role="exploratory" if scope in WEB else "primary", **asdict(estimate)))
    save(pd.DataFrame(rows), out, "noise_ceiling.csv")


def agent_analysis(results, frames, outcomes, raw, scale, out):
    ablation = importlib.import_module("23_run_p0_p1_robustness")
    meta = raw["agentdojo"][["task_id", "agentdojo_case_type", "agentdojo_user_task"]]
    agent = frames["agentdojo"].merge(meta, on="task_id", validate="one_to_one")
    agent["base_group"] = agent.domain + "::" + agent.agentdojo_user_task.astype(str)
    stripped = ablation.build_payload_stripped_agentdojo(agent, scale)
    mask = agent.agentdojo_case_type.eq("security_case")
    if (mask.sum(), (~mask).sum(), agent.base_group.nunique()) != (629, 97, 97):
        raise AssertionError("Unexpected AgentDojo identity counts")
    for label, keep in (("all", mask | ~mask), ("security", mask), ("utility", ~mask)):
        for version, features in (("full", agent), ("stripped", stripped)):
            for modality in ("structural", "text", "combined"):
                results.cv(f"agentdojo_{label}_{version}", features.loc[keep], modality, group="base_group")

    matrix = outcomes["agentdojo"].pivot(index="task_id", columns="model", values="success")
    matrix = matrix.loc[agent.task_id]
    security_mask = matrix.loc[agent.loc[mask, "task_id"]].notna()
    utility_mask = matrix.loc[agent.loc[~mask, "task_id"]].notna()
    common_all = matrix.columns[matrix.notna().all()]
    common_types = matrix.columns[security_mask.any() & utility_mask.any()]
    table = pd.DataFrame({"model": matrix.columns, "security_tasks": security_mask.sum(),
                          "utility_tasks": utility_mask.sum(), "all_tasks": matrix.notna().sum()})
    save(table.reset_index(drop=True), out, "agentdojo_run_overlap.csv")
    geometry = []
    for index, (pattern, ids) in enumerate(matrix.groupby(matrix.notna().apply(tuple, axis=1), sort=False).groups.items(), 1):
        ids = list(ids)
        run_ids = matrix.columns[np.asarray(pattern, dtype=bool)]
        panel = matrix.loc[ids, run_ids]
        if panel.isna().any().any():
            raise AssertionError("Incomplete observation-mask cohort")
        part = stripped.set_index("task_id").loc[ids].reset_index()
        part["failure_rate"] = 1.0 - panel.mean(axis=1).to_numpy()
        tag = f"agentdojo_exact_run_cohort_{index}"
        for modality in ("structural", "text", "combined"):
            results.cv(tag, part, modality, group="base_group")
        geometry.append(dict(study=tag, tasks=len(part), runs=len(run_ids),
                             security=int(part.agentdojo_case_type.eq("security_case").sum()),
                             utility=int(part.agentdojo_case_type.eq("user_only").sum()),
                             run_ids=list(run_ids)))
    for label, ids in (("strict_complete_all_726", common_all), ("any_both_task_types", common_types)):
        geometry.append(dict(study=label, tasks=len(agent), runs=len(ids), run_ids=list(ids)))
    for label, keep in (("security", mask), ("utility", ~mask)):
        part = stripped.loc[keep].copy()
        panel = matrix.loc[part.task_id].dropna(axis=1)
        if panel.empty:
            continue
        part["failure_rate"] = 1.0 - panel.mean(axis=1).to_numpy()
        tag = f"agentdojo_{label}_common_runs"
        for modality in ("structural", "text", "combined"):
            results.cv(tag, part, modality, group="base_group")
        geometry.append(dict(study=tag, tasks=len(part), runs=panel.shape[1], run_ids=list(panel.columns)))
    if len(common_all):
        part = stripped.copy()
        part["failure_rate"] = 1.0 - matrix[common_all].mean(axis=1).to_numpy()
        for modality in ("structural", "text", "combined"):
            results.cv("agentdojo_common_run_cohort", part, modality, group="base_group")
    (out / "agentdojo_cohorts.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    return agent, stripped


def rasch_analysis(results, frames, outcomes, out):
    rows = []
    for scope in DENSE:
        frame, cells = frames[scope], outcomes[scope]
        pivot = cells.pivot(index="task_id", columns="model", values="success")
        complete = pivot.columns[pivot.notna().all()]
        panels = {"archived": cells}
        if 0 < len(complete) < len(pivot.columns):
            panels["complete_run_panel"] = cells[cells.model.isin(complete)]
        for panel, observed in panels.items():
            fit = fit_rasch(observed)
            if not fit.diagnostics["converged"]:
                raise RuntimeError(f"Rasch failed in {scope}/{panel}")
            target = frame.drop(columns="failure_rate").merge(task_rate_statistics(observed)[["task_id", "failure_rate"]],
                                                              on="task_id", validate="one_to_one")
            target = target.merge(fit.task_parameters, on="task_id", validate="one_to_one")
            corrected_rho = np.nan
            if len(observed) == len(target) * observed.model.nunique():
                # Solve the exact common-panel item score equation to preserve tied raw rates.
                ability = fit.run_parameters.rasch_ability.to_numpy()
                m = len(ability)
                exact_rate = target.failure_rate.round(12)
                roots = {p: brentq(lambda b: expit(b - ability).sum() + 1e-4*b - m*p, -60, 60)
                         for p in exact_rate.unique()}
                target["exact_monotone_beta"] = exact_rate.map(roots)
                corrected_rho = safe_spearman(exact_rate, target.exact_monotone_beta)
            rows.append(dict(scope=scope, panel=panel, complete_runs=len(complete),
                             rho_raw_beta=safe_spearman(target.failure_rate, target.rasch_difficulty),
                             rho_exact_common_panel=corrected_rho,
                             rho_atdi_raw=safe_spearman(target.atdi_score, target.failure_rate),
                             rho_atdi_beta=safe_spearman(target.atdi_score, target.rasch_difficulty),
                             **fit.diagnostics))
            columns = ["task_id", "failure_rate", "atdi_score", "rasch_difficulty", "observed_run_count"]
            if "exact_monotone_beta" in target:
                columns.append("exact_monotone_beta")
            save(target[columns],
                 out, f"rasch_{scope}_{panel}_tasks.csv")
            save(fit.run_parameters, out, f"rasch_{scope}_{panel}_runs.csv")
            for group in (None, "cv_group"):
                results.cv(f"{scope}_rasch_{panel}", target, target="rasch_difficulty", group=group)
    save(pd.DataFrame(rows), out, "rasch_diagnostics.csv")


def swe_sensitivity(results, frame, raw, out):
    ordered = raw.set_index("task_id").loc[frame.task_id].reset_index()
    legacy = extract_structural_features(ordered)
    no_patch = ordered.copy()
    for index, row in ordered.iterrows():
        statement = row.task_description.split(". Issue: ", 1)[-1].split(". Hints:", 1)[0]
        for col, value in swe_task_fields(row.task_description, statement).items():
            no_patch.loc[index, col] = value
    no_patch = extract_structural_features(no_patch)
    for name, variant in (("legacy", legacy), ("no_patch_hints_retained", no_patch)):
        variant = variant.assign(failure_rate=frame.failure_rate, cv_group=frame.cv_group)
        for group in (None, "cv_group"):
            results.cv(f"swebench_{name}", variant, group=group)
    original = pd.read_csv(ROOT / "results/supplemental_group_semantic_irt/random_vs_group_comparison.csv")
    original = original[original.base_scope.eq("swebench") & original.modality.eq("structural")]
    save(original, out, "swe_original_manuscript_protocol.csv")

    X, y = frame[NUMERIC_FEATURES].to_numpy(float), frame.failure_rate.to_numpy()
    rows = []
    choices = results.selections
    for group in (None, "cv_group"):
        label = group or "random"
        fitted = pd.concat(choices)
        selected = fitted[(fitted.study == "swebench") & (fitted.split == label)
                          & (fitted.modality == "structural")].set_index(["seed", "fold"])
        groups = frame[group].to_numpy(str) if group else None
        for seed in SEEDS:
            for fold, (train, test) in enumerate(splits(len(y), groups, seed, 5)):
                model = make_pipeline(StandardScaler(), Ridge(alpha=selected.loc[(seed, fold), "alpha"], solver="lsqr"))
                model.fit(X[train], y[train])
                importance = permutation_importance(model, X[test], y[test], n_repeats=10,
                    scoring="neg_root_mean_squared_error", random_state=seed+fold)
                rows.extend(dict(scope="swebench", split=label, seed=seed, fold=fold,
                                 feature=feature, delta_rmse=value, permutation_std=spread)
                            for feature, value, spread in zip(NUMERIC_FEATURES, importance.importances_mean,
                                                              importance.importances_std))
    save(pd.DataFrame(rows), out, "swe_heldout_importance.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/dtdi_reviewer_20261201")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    canonical, raw, repaired, web, scale, frames, outcomes = load_inputs()
    noise_table(frames, outcomes, out)
    (out / "scale_params.json").write_text(json.dumps(scale, indent=2), encoding="utf-8")
    frames["swebench"]["cv_group"] = frames["swebench"].domain
    terminal = pd.read_csv(ARCHIVE / "metadata/terminalbench_task_metadata.csv").set_index("task_id")
    frames["terminalbench"]["cv_group"] = frames["terminalbench"].task_id.map(terminal.category)
    results = Results()
    with threadpool_limits(limits=1):
        agent, stripped = agent_analysis(results, frames, outcomes, repaired, scale, out)
        frames["agentdojo"]["cv_group"] = frames["agentdojo"].task_id.map(agent.set_index("task_id").base_group)
        for scope, frame in frames.items():
            print(f"[prediction] {scope}", flush=True)
            for modality in ("structural", "text", "combined"):
                results.cv(scope, frame, modality)
                if scope in DENSE:
                    results.cv(scope, frame, modality, group="cv_group")
        swe_sensitivity(results, frames["swebench"], raw["swebench_verified"], out)
        rasch_analysis(results, frames, outcomes, out)
        results.write(out)
        from dtdi_reviewer_outputs import make_outputs
        make_outputs(out, canonical, raw, repaired, web, scale, frames, outcomes, results, agent, stripped)
    results.write(out)


if __name__ == "__main__":
    main()
