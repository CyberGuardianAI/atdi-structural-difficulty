#!/usr/bin/env python
"""Verify the reviewer results against fold artifacts, expected cohorts and LaTeX."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def verify_human_audit(path, reference, paper):
    labels = pd.read_csv(path/"paired_labels.csv").set_index("audit_id")
    auto = pd.read_csv(reference).set_index("audit_id")
    assert labels.index.is_unique and labels.index.equals(auto.index)
    assert labels.scope.equals(auto.scope)
    agreement = pd.read_csv(path/"agreement.csv")
    summary = json.loads((path/"annotation_validation.json").read_text())
    assert not agreement.duplicated(["scope","comparison","field"]).any()
    match = {"independent_A_vs_B": ("A", "B"), "A_vs_auto": ("A", "auto"), "B_vs_auto": ("B", "auto")}
    if summary["gold_labels_available"]:
        gold = pd.read_csv(path/"human_gold_labels.csv").set_index("audit_id")
        match["gold_vs_auto"] = ("gold", "auto")
    for row in agreement.itertuples(index=False):
        left, right = match[row.comparison]
        columns = {"A": labels[f"{row.field}_A"], "B": labels[f"{row.field}_B"], "auto": auto[row.field]}
        if summary["gold_labels_available"]:
            columns["gold"] = gold[row.field]
        selected = pd.concat([columns[left], columns[right]], axis=1)
        if row.scope != "all":
            selected = selected.loc[labels.scope.eq(row.scope)]
        valid = selected.dropna()
        a, b = valid.to_numpy(float).T
        assert len(selected) == row.n_in_scope and len(a) == row.n
        assert len(selected)-len(a) == row.n_excluded
        if hasattr(row, "n_scored"):
            assert row.n_scored == len(a) and row.n_abstained == len(selected)-len(a)
        n_exact = int((a == b).sum())
        assert n_exact == row.n_exact
        expected = [n_exact/len(a), (abs(a-b) <= row.tolerance).mean()] if len(a) else [np.nan, np.nan]
        expected.append(valid.rank().corr().iloc[0,1] if len(a) > 1 else np.nan)
        kappa = np.nan
        if len(a) and row.comparison == "independent_A_vs_B":
            independent_mse = np.square(a[:,None]-b[None,:]).mean()
            if independent_mse:
                kappa = 1 - np.square(a-b).mean()/independent_mse
        np.testing.assert_allclose([row.exact_agreement, row.agreement_within_tolerance,
                                    row.spearman, row.quadratic_weighted_kappa],
                                   [*expected, kappa], rtol=0, atol=1e-12, equal_nan=True)
    assert len(labels) == summary["n_tasks"]
    missing_count = sum(sum(fields.values()) for fields in summary["missing_labels"].values())
    assert len(pd.read_csv(path/"missing_annotations.csv")) == missing_count
    counts_path = path/"abstention_by_field.csv"
    if counts_path.is_file():
        counts = pd.read_csv(counts_path)
        assert not counts.duplicated(["annotator","scope","field"]).any()
        for row in counts.itertuples(index=False):
            values = labels[f"{row.field}_{row.annotator}"]
            if row.scope != "all":
                values = values.loc[labels.scope.eq(row.scope)]
            assert (row.n_in_scope,row.n_scored,row.n_abstained) == (
                len(values), int(values.notna().sum()), int(values.isna().sum()))
        for who in ("A","B"):
            columns = [col for col in labels if col.endswith("_"+who)]
            assert len(columns) == summary["n_fields"]
            missing_tasks = int(labels[columns].isna().any(axis=1).sum())
            assert missing_tasks == summary["tasks_with_abstention"][who]
            assert missing_tasks/len(labels) == summary["abstention_task_rate"][who]
    pending_count = summary["n_tasks_for_adjudication"]
    if pending_count:
        assert len(pd.read_csv(path/"adjudication_template.csv")) == pending_count
    assert (path/"human_gold_labels.csv").is_file() == summary["gold_labels_available"]
    source = (paper/"supplement.tex").read_text(encoding="utf-8")
    assert "tab:human-agreement" in source and "pending independent completed forms" not in source
    if summary.get("agreement_only"):
        assert counts_path.is_file() and "tab:human-agreement-by-scope" in source
        assert not any((path/name).is_file() for name in
                       ("adjudication_template.csv","disagreements_for_adjudication.csv"))
        for who in ("A","B"):
            input_path = path/"inputs"/f"completed_{who}.csv"
            if input_path.is_file():
                assert hashlib.sha256(input_path.read_bytes()).hexdigest() == summary["input_sha256"][f"annotator_{who}"]
    print(f"Verified {len(agreement)} human audit statistic rows across {len(labels)} original tasks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--human-results", type=Path)
    parser.add_argument("--audit-aggregates", type=Path)
    args = parser.parse_args()
    if args.human_results and not args.paper:
        parser.error("--human-results requires --paper")
    out, paper = args.results, args.paper
    cv = pd.read_csv(out/"nested_metrics.csv")
    oof = pd.read_csv(out/"nested_predictions.csv.gz", keep_default_na=False)
    keys = ["study", "target_name", "modality", "split", "n_tasks"]
    assert not oof.duplicated(keys+["task_id","seed"]).any()
    assert oof.groupby(keys+["task_id"]).seed.nunique().eq(3).all()
    grouped = oof[oof.group.ne("")]
    assert grouped.groupby(keys+["group","seed"]).outer_fold.nunique().eq(1).all()
    recomputed = oof.groupby(keys+["task_id"], as_index=False).agg(target=("target","first"),
                    prediction=("prediction","mean"))
    metrics = recomputed.groupby(keys).apply(lambda group:r2_score(group.target,group.prediction),
                                               include_groups=False).rename("r2_reproduced").reset_index()
    check = cv.merge(metrics,on=keys,validate="one_to_one")
    assert len(check)==len(cv)==len(metrics)
    np.testing.assert_allclose(check.r2,check.r2_reproduced,atol=1e-12,rtol=0)
    index = cv.set_index(keys)
    assert round(index.loc[("swebench","failure_rate","structural","random",500),"r2"],3)==-.001
    assert round(index.loc[("swebench","failure_rate","structural","cv_group",500),"r2"],3)==-.041
    assert round(index.loc[("swebench_legacy","failure_rate","structural","cv_group",500),"r2"],3)==.077
    original = pd.read_csv(out/"swe_original_manuscript_protocol.csv")
    assert round(original.r2_group_heldout.item(),3)==.095
    cohorts = json.loads((out/"agentdojo_cohorts.json").read_text())
    assert {r["study"]:r["runs"] for r in cohorts}["strict_complete_all_726"]==0
    assert {r["study"]:r["runs"] for r in cohorts}["any_both_task_types"]==0
    rasch = pd.read_csv(out/"rasch_diagnostics.csv")
    assert rasch.converged.all()
    assert rasch.rho_exact_common_panel.dropna().tolist()==[1.0,1.0]
    vwa = json.loads((out/"vwa_audit.json").read_text())
    assert (vwa["validation_rows"],vwa["official_intent_exact_matches"],vwa["official_tasks"],vwa["templates"])==(200,200,100,74)
    cells = pd.read_csv(out/"vwa_trajectory_cells.csv")
    assert cells.groupby("official_id").model.nunique().eq(3).all()
    audit = out/"human_audit"
    manifest = pd.read_csv(audit/"sample_manifest.csv")
    assert len(manifest)==88 and manifest.audit_id.is_unique
    for person in ("A","B"):
        form_path = audit/f"annotator_{person}.csv"
        if form_path.is_file():
            assert set(pd.read_csv(form_path).audit_id)==set(manifest.audit_id)
    if paper:
        for name in ("main","supplement"):
            source = (paper/f"{name}.tex").read_text(encoding="utf-8")
            assert "gold-patch" not in source and "ATDI vs. gold" not in source
            assert "-0.041" in source and "-0.001" in source
            assert (paper/f"{name}.pdf").read_bytes().startswith(b"%PDF")
    if args.human_results:
        verify_human_audit(args.human_results, audit/"automatic_reference_keep_blind.csv", paper)
    if args.audit_aggregates:
        agreement = pd.read_csv(args.audit_aggregates/"agreement.csv")
        abstention = pd.read_csv(args.audit_aggregates/"abstention_by_field.csv")
        for frame in (agreement, abstention):
            assert frame.n_scored.ge(0).all() and frame.n_abstained.ge(0).all()
            assert frame.n_scored.add(frame.n_abstained).eq(frame.n_in_scope).all()
        totals = agreement[agreement.scope.eq("all") & agreement.comparison.eq("independent_A_vs_B")]
        assert totals.n_in_scope.eq(len(manifest)).all() and len(totals)==4
        assert totals.quadratic_weighted_kappa.round(3).agg(["min","max"]).tolist()==[.682,.904]
        print(f"Verified the published counts for {len(agreement)} agreement rows.")
    print(f"Verified {len(cv)} CV rows, {len(oof)} OOF predictions, group isolation, both SWE histories, "
          "Rasch panels, VisualWebArena linkage, and the audit sample.")


if __name__=="__main__":
    main()
