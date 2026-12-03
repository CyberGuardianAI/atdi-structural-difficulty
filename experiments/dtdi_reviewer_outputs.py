"""Audits, matched subset replay and figure regeneration for the ATDI revision."""
from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from atdi.difficulty import DEFAULT_WEIGHTS, add_atdi_with_scale, fit_robust_scale_params, scale_with_params
from atdi.evaluation import exact_top_fraction_labels, safe_spearman, stable_seed
from atdi.features import NUMERIC_FEATURES, extract_structural_features, feature_provenance

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/full"
ARCHIVE = ROOT / "results/corrected_inputs_20261025"
FIELDS = ["dependency_depth", "min_required_steps", "observability_gap", "num_constraints"]
BANDS = ["easy", "medium", "hard", "extreme"]
VWA_SITES = ("classifieds", "reddit", "shopping")
VWA_REPO = "https://github.com/web-arena-x/visualwebarena/tree/89f5af29305c3d1e9f97ce4421462060a70c9a03/config_files/vwa"


def save(frame, out, name):
    frame.to_csv(out / name, index=False)


def profile_table(canonical, out):
    rows = []
    balanced = fit_robust_scale_params(canonical, mode="benchmark_balanced")
    for benchmark, part in canonical.groupby("benchmark", sort=True):
        lobo = fit_robust_scale_params(canonical[canonical.benchmark.ne(benchmark)])
        for scheme, cohort in (("task_weighted_pooled", part),
                               ("benchmark_balanced", add_atdi_with_scale(part, balanced)),
                               ("leave_one_benchmark_out", add_atdi_with_scale(part, lobo))):
            rows.append(dict(scheme=scheme, benchmark=benchmark, n=len(part), domains=part.domain.nunique(),
                             families=part.task_family.nunique(), mean_atdi=cohort.atdi_score.mean(),
                             median_atdi=cohort.atdi_score.median(), **cohort.difficulty_bin.value_counts().to_dict()))
    frame = pd.DataFrame(rows)
    save(frame, out, "canonical_profiles_scaling_sensitivity.csv")
    save(frame[frame.scheme.eq("task_weighted_pooled")], out, "canonical_profile_primary.csv")


def feature_audit(raw, repaired, web, scale, out):
    inputs = {**repaired, **{f"web/{scope}": part for scope, part in web.groupby("benchmark")}}
    tables = []
    for scope, tasks in inputs.items():
        labels = feature_provenance(tasks)[["task_id", *NUMERIC_FEATURES]].assign(scope=scope)
        tables.append(labels.melt(id_vars=["scope", "task_id"], var_name="field", value_name="source"))
    provenance = pd.concat(tables, ignore_index=True)
    save(provenance, out, "feature_provenance_cells.csv.gz")
    counts = provenance.groupby(["scope", "field", "source"]).size().rename("cells").reset_index()
    counts["scope_note"] = np.where(counts.scope.str.startswith("web/") | counts.scope.eq("terminalbench"),
                                    "rule-completed", "adapter plus ParseText")
    save(counts, out, "feature_provenance_summary.csv")

    forms = out / "human_audit"
    forms.mkdir(exist_ok=True)
    sample_inputs = {k: v for k, v in inputs.items() if k.startswith("web/") or k == "terminalbench"}
    sample_inputs["agentdojo"] = raw["agentdojo"].loc[raw["agentdojo"].agentdojo_case_type.eq("user_only")]
    chosen = []
    for scope, tasks in sample_inputs.items():
        features = add_atdi_with_scale(extract_structural_features(tasks), scale).sort_values("task_id")
        features["quartile"] = pd.qcut(features.atdi_score.rank(method="first"), 4, labels=False) + 1
        n = 10 if scope.startswith("web/") else 24
        for quartile, part in features.groupby("quartile"):
            seed = stable_seed(f"human-audit:{scope}:{quartile}", 20261201)
            selected = part.sample(n=n//4 + int(quartile <= n%4), random_state=seed)
            chosen.append(selected.assign(scope=scope))
    sample = pd.concat(chosen, ignore_index=True)
    sample["audit_id"] = [f"ATDI-{i:03d}" for i in range(1, len(sample)+1)]
    save(sample[["audit_id", "scope", "task_id", "quartile"]], forms, "sample_manifest.csv")
    save(sample[["audit_id", "scope", *FIELDS]], forms, "automatic_reference_keep_blind.csv")
    blind = sample[["audit_id", "scope", "task_description"]].copy()
    # Prevent spreadsheet formula interpretation of imported text cells.
    blind["task_description"] = blind.task_description.map(
        lambda value: "'" + value if value.startswith(("=", "+", "-", "@")) else value)
    for field in [*FIELDS, "evidence_notes"]:
        blind[field] = ""
    for i, annotator in enumerate(("A", "B")):
        path = forms / f"annotator_{annotator}.csv"
        if not path.exists():
            blind.sample(frac=1, random_state=20261201+i).to_csv(path, index=False, encoding="utf-8-sig")


def clean_goal(text):
    return " ".join(re.split(r"\nInput image \d+/\d+ below", str(text), maxsplit=1)[0].split())


def vwa_audit(results, web, outcomes, scale, out):
    configs = []
    for site in VWA_SITES:
        path = FULL / f"web_arb/vwa_official_configs/test_{site}.raw.json"
        records = json.loads(path.read_text(encoding="utf-8"))
        for item in records:
            image = item.get("image") or []
            paths = [image] if isinstance(image, str) else image
            human_template = item.get("intent_template_id")
            template = f"{site}:{human_template}" if human_template is not None else f"{site}:missing:{item['task_id']}"
            configs.append(dict(official_id=len(configs), site=site, local_id=item["task_id"], template=template,
                                official_goal=clean_goal(item["intent"]), image_paths=json.dumps(sorted(paths))))
    official = pd.DataFrame(configs)
    tasks = web[web.benchmark.eq("visualwebarena")].copy()
    identity = tasks.task_id.str.extract(r"^visualwebarena::visualwebarena\.(?:(resized)\.)?(\d+)$")
    tasks["variant"] = identity[0].fillna("original")
    tasks["official_id"] = identity[1].astype(int)
    tasks = tasks.merge(official, on="official_id", validate="many_to_one")
    tasks["goal_body"] = tasks.task_description.map(clean_goal)
    tasks["matches_official_intent"] = tasks.goal_body.eq(tasks.official_goal)
    tasks["input_image_url"] = tasks.task_description.str.extract(r"url: '([^']+)'", expand=False)
    cells = outcomes["visualwebarena"].merge(tasks[["task_id", "official_id", "variant"]], on="task_id",
                                             validate="many_to_one")
    annotations = pd.read_csv(FULL / "agentrewardbench_annotations.csv")
    annotations = annotations[annotations.benchmark.eq("visualwebarena")].copy()
    annotations = annotations[annotations.trajectory_success.isin(["Successful", "Unsuccessful"])]
    annotations["task_id"] = "visualwebarena::" + annotations.task_id
    provenance = annotations.groupby(["task_id", "model_name"]).agg(experiments=("exp_name", "nunique"),
        annotation_rows=("exp_name", "size")).reset_index().rename(columns={"model_name": "model"})
    cells = cells.merge(provenance, on=["task_id", "model"], validate="one_to_one")
    save(cells, out, "vwa_trajectory_cells.csv")
    save(tasks.drop(columns=["task_description", "input_image_url", "official_goal", "goal_body"]), out, "vwa_identity.csv")
    if len(tasks) != 200 or tasks.official_id.nunique() != 100 or not tasks.groupby("official_id").variant.nunique().eq(2).all():
        raise AssertionError("Unexpected VisualWebArena pairing")
    if not tasks.groupby("official_id").goal_body.nunique().eq(1).all():
        raise AssertionError("Paired VWA goal text differs after image annotation removal")
    if not tasks.matches_official_intent.all():
        raise AssertionError("VisualWebArena global ID mapping disagrees with official task intent")
    paths = tasks.drop_duplicates("official_id")[["official_id","image_paths"]].copy()
    paths["image_path"] = paths.image_paths.map(json.loads)
    paths = paths.explode("image_path").dropna(subset="image_path")
    shared = paths[paths.image_path.duplicated(keep=False)].drop(columns="image_paths")
    save(shared, out, "vwa_shared_image_references.csv")
    # Distinct filenames can still contain the same bytes. This audit uses released references.
    variants = []
    tasks = tasks.assign(base_task=tasks.official_id.astype(str))
    variant_rates = cells.groupby("task_id").success.mean().rsub(1).rename("failure_rate")
    v = tasks.merge(variant_rates, on="task_id", validate="one_to_one")
    variants.append(("vwa_archived_rows", v, "base_task", False))
    variants.append(("vwa_200_goal_cleaned_grouped", v, "base_task", True))
    for variant, group in v.groupby("variant"):
        variants.append((f"vwa_{variant}_only", group, None, True))
    unique = v.sort_values("task_id").drop_duplicates("official_id").copy()
    unique["task_id"] = "visualwebarena::official." + unique.base_task
    # Each official task contributes one observed result from each of the three run columns.
    per_run = cells.groupby(["official_id", "model"]).success.mean().reset_index()
    pooled = per_run.groupby("official_id").success.agg(["mean", "size"])
    if not pooled["size"].eq(3).all():
        raise AssertionError("VWA pooled task eligibility")
    unique["failure_rate"] = 1 - unique.official_id.map(pooled["mean"])
    templates = unique.sort_values("official_id").drop_duplicates("template")
    variants.extend([("vwa_100_pooled", unique, None, True),
                     ("vwa_100_template_grouped", unique, "template", True),
                     ("vwa_one_per_template", templates, None, True)])
    rows = []
    for name, part, group, normalize in variants:
        if normalize:
            part = part.assign(task_description=part.goal_body)
        metrics_frame = add_atdi_with_scale(extract_structural_features(part), scale).merge(
            part[["task_id", "failure_rate", "base_task", "template"]], on="task_id", validate="one_to_one")
        hard, _ = exact_top_fraction_labels(metrics_frame.failure_rate, metrics_frame.task_id)
        fit = results.cv(name, metrics_frame, group=group)
        rows.append(dict(analysis=name, n_tasks=len(part), n_base_tasks=part.official_id.nunique(),
                         n_templates=part.template.nunique(), atdi_auroc=roc_auc_score(hard, metrics_frame.atdi_score),
                         structural_r2=fit["r2"], structural_oof_auroc=fit["auroc"]))
    save(pd.DataFrame(rows), out, "vwa_sensitivity.csv")
    (out / "vwa_audit.json").write_text(json.dumps(dict(source=VWA_REPO, validation_rows=len(tasks), official_tasks=100,
        templates=unique.template.nunique(), official_intent_exact_matches=int(tasks.matches_official_intent.sum()),
        unique_goal_bodies=v.goal_body.nunique(), image_tasks=paths.official_id.nunique(),
        shared_image_references=shared.image_path.nunique(), paired_variants=100,
        repeated_experiments=int(cells.experiments.gt(1).sum())), indent=2), encoding="utf-8")


def weights_and_thresholds(frames, scale, out):
    rng = np.random.default_rng(20261201)
    weight_keys = list(DEFAULT_WEIGHTS)
    random_weights = rng.dirichlet(np.ones(len(weight_keys)), 200)
    rows, thresholds = [], []
    for scope, frame in frames.items():
        X = np.stack([scale_with_params(frame[c], scale[c]) for c in weight_keys], axis=1)
        pca = np.abs(PCA(n_components=1).fit(X).components_[0])
        score_maps = {"atdi": frame.atdi_score, "equal": X.mean(axis=1), "abs_pc1": X @ pca}
        for col in NUMERIC_FEATURES:
            score_maps[f"scalar/{col}"] = frame[col]
        hard, _ = exact_top_fraction_labels(frame.failure_rate, frame.task_id)
        for method, score in score_maps.items():
            rows.append(dict(scope=scope, method=method, auroc=roc_auc_score(hard, score),
                             spearman=safe_spearman(frame.failure_rate, score)))
        for i, weights in enumerate(random_weights):
            rows.append(dict(scope=scope, method=f"random_weight/{i:03}", auroc=roc_auc_score(hard, X @ weights)))
        for fraction in (0.20, 0.25, 0.30, 1/3, 0.50):
            hard, info = exact_top_fraction_labels(frame.failure_rate, frame.task_id, fraction)
            values = []
            for _ in range(1000):
                ranking = np.lexsort((rng.random(len(frame)), -frame.failure_rate.to_numpy()))
                label = np.zeros(len(frame))
                label[ranking[:int(np.ceil(fraction*len(frame)))]] = 1
                values.append(roc_auc_score(label, frame.atdi_score))
            low, high = np.quantile(values, [0.025, 0.975])
            thresholds.append(dict(scope=scope, fraction=fraction, **info,
                                   auroc=roc_auc_score(hard, frame.atdi_score), tie_low=low, tie_high=high))
    save(pd.DataFrame(rows), out, "weight_sensitivity.csv")
    save(pd.DataFrame(thresholds), out, "threshold_sensitivity.csv")


def external_and_figures(out):
    figures = importlib.import_module("26_make_final_figures")
    figures.RESULTS = out
    figures.OUT = out / "figures"
    figures.OUT.mkdir(exist_ok=True)
    figures.figure_framework(proxy_label="human ratings | validation-unit audit")
    figures.figure_profiles()
    figures.figure_predictivity(structural_label="Structural OOF rate prediction")
    figures.figure_monotonicity()
    figures.figure_permutation_importance()
    human = pd.read_csv(out / "P1_human_difficulty_proxy.csv")
    fig, ax = plt.subplots(figsize=(5.4, 2.2), layout="constrained")
    labels = ["Overall", "Visual", "Reasoning"]
    ax.barh(labels, human.spearman, color=["#5F8FB8", "#88AFCE", "#B5C7D8"], height=.56)
    ax.invert_yaxis()
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=4)
    ax.set_xlim(0, .55)
    ax.set_xlabel(r"Spearman $\rho$ with ATDI (100 VisualWebArena tasks)")
    ax.spines[["top", "right"]].set_visible(False)
    figures.save_all(fig, "fig_external_proxies_ultraclear")


def support_legacy_figures(out, frames, results):
    # Feed the established plotters with the updated estimates.
    structural = pd.DataFrame(results.metrics)
    structural = structural[(structural.study.isin(frames)) & (structural.split == "random")]
    structural = structural.rename(columns={"study":"scope","auroc":"raw_auroc"}).assign(target="classification")
    save(structural, out, "P0_nested_cv_ensemble_metrics.csv")
    old = pd.read_csv(ROOT / "results/final_revision/P1_heldout_permutation_importance_summary.csv")
    data = pd.read_csv(out / "swe_heldout_importance.csv")
    newer = data[data.split.eq("random")].groupby(["scope","feature"]).delta_rmse.agg(
        heldout_rmse_increase_mean="mean", heldout_rmse_increase_std="std", folds="size").reset_index()
    save(pd.concat([old[old.scope.ne("swebench")], newer]), out, "P1_heldout_permutation_importance_summary.csv")


def make_outputs(out, canonical, raw, repaired, web, scale, frames, outcomes, results, agent, stripped):
    print("[audit] VisualWebArena identity and sensitivity", flush=True)
    vwa_audit(results, web, outcomes, scale, out)
    profile_table(canonical, out)
    feature_audit(raw, repaired, web, scale, out)
    p0 = importlib.import_module("23_run_p0_p1_robustness")
    subset = importlib.import_module("24_run_subset_inference")
    auxiliary = importlib.import_module("25_run_auxiliary_validations")
    print("[audit] fixed-score diagnostics and matched subset replays", flush=True)
    scalar_rows, random_rows = [], []
    for scope, frame in {**frames, "agentdojo_all_stripped": stripped,
                         "agentdojo_security_full": agent[agent.agentdojo_case_type.eq("security_case")],
                         "agentdojo_security_stripped": stripped[stripped.agentdojo_case_type.eq("security_case")]}.items():
        frame, _ = p0.add_exact_labels(scope, frame)
        scalar_rows.extend(p0.scalar_rows(scope, frame, scale))
        if scope in frames:
            control, _ = p0.random_score_control(frame.hard_label_exact25, frame.failure_rate,
                                                 n_draws=1000, seed=stable_seed(scope))
            random_rows.append(control.assign(scope=scope))
    save(pd.DataFrame(scalar_rows), out, "P0_scalar_directional_metrics.csv")
    if random_rows:
        save(pd.concat(random_rows), out, "random_controls.csv")
    weights_and_thresholds(frames, scale, out)
    per_run, summary = auxiliary.monotonicity(canonical)
    save(per_run, out, "P0_capability_monotonicity_per_run.csv")
    save(summary, out, "P0_capability_monotonicity_summary.csv")
    save(auxiliary.human_proxy(scale), out, "P1_human_difficulty_proxy.csv")
    repeats = pd.concat([subset.scope_repeats(scope, canonical[canonical.benchmark.eq(config["benchmark"])],
                    outcomes[scope], config["budgets"]) for scope, config in subset.SCOPE_CONFIG.items()])
    save(repeats, out, "P0_subset_matched_repeats.csv.gz")
    save(subset.summary(repeats), out, "P0_subset_matched_summary.csv")
    save(subset.paired_primary_inference(repeats), out, "P0_subset_primary_atdi_stratified.csv")
    save(subset.random_reference_inference(repeats), out, "P0_subset_random_reference_inference_holm.csv")
    columns = ["task_id", "atdi_score", "difficulty_bin", "failure_rate", *NUMERIC_FEATURES]
    save(frames["swebench"][columns], out, "swe_clean_task_scores.csv.gz")
    support_legacy_figures(out, frames, results)
    external_and_figures(out)
