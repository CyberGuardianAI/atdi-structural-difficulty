#!/usr/bin/env python
"""Score the two independently completed ATDI annotation forms."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

FIELDS = ["dependency_depth", "min_required_steps", "observability_gap", "num_constraints"]
ANCHORS = np.linspace(0, 1, 5)
DEFAULT = Path(__file__).resolve().parents[1] / "results/dtdi_reviewer_20261201/human_audit"


def indexed_csv(path):
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False).set_index("audit_id")
    if not frame.index.is_unique or (frame.index == "").any():
        raise ValueError(f"{path.name}: empty or duplicate audit IDs")
    return frame


def read_form(path, expected, *, template=None, allow_missing=False):
    form = indexed_csv(path)
    if set(form.index) != set(expected):
        raise ValueError(f"{path.name}: annotation IDs differ from the expected set")
    form = form.reindex(expected)
    if template is not None:
        original = indexed_csv(template).reindex(expected)
        for field in ("scope", "task_description"):
            normalize = lambda values: values.str.replace("\r\n", "\n", regex=False)
            mismatch = normalize(form[field]).ne(normalize(original[field]))
            if mismatch.any():
                raise ValueError(f"{path.name}: {field} changed for {form.index[mismatch].tolist()}")
    raw = form[FIELDS].apply(lambda values: values.astype(str).str.strip())
    labels = raw.apply(pd.to_numeric, errors="coerce")
    if (raw.ne("") & labels.isna()).any().any():
        raise ValueError(f"{path.name}: nonnumeric annotation values")
    if not allow_missing and labels.isna().any().any():
        raise ValueError(f"{path.name}: incomplete numeric labels {labels.isna().sum().to_dict()}")
    for field in FIELDS:
        values = labels[field]
        if field == "observability_gap":
            valid = values.isin(ANCHORS)
        else:
            minimum = 0 if field == "num_constraints" else 1
            valid = (values >= minimum) & (values % 1 == 0)
        invalid = values.notna() & ~valid
        if invalid.any():
            raise ValueError(f"{path.name}: invalid {field} labels for {labels.index[invalid].tolist()}")
    paired_depth = labels[["dependency_depth", "min_required_steps"]].dropna()
    invalid_depth = paired_depth.dependency_depth.gt(paired_depth.min_required_steps)
    if invalid_depth.any():
        raise ValueError(f"{path.name}: dependency depth exceeds steps for {paired_depth.index[invalid_depth].tolist()}")
    if "evidence_notes" not in form or form.evidence_notes.str.strip().eq("").any():
        raise ValueError(f"{path.name}: provide evidence notes for every row")
    if not labels.notna().any().any():
        raise ValueError(f"{path.name}: no submitted numeric labels")
    return labels, form.evidence_notes


def scores(left, right, scopes, comparison):
    rows = []
    for scope in ["all", *sorted(scopes.unique())]:
        keep = np.ones(len(scopes), dtype=bool) if scope == "all" else scopes.eq(scope).to_numpy()
        for field in FIELDS:
            eligible = keep & left[field].notna().to_numpy() & right[field].notna().to_numpy()
            a = left[field].to_numpy(float)[eligible]
            b = right[field].to_numpy(float)[eligible]
            n = len(a)
            spearman = spearmanr(a, b).statistic if np.unique(a).size > 1 and np.unique(b).size > 1 else np.nan
            kappa = np.nan
            if comparison == "independent_A_vs_B" and n:
                aa, bb = (np.rint(a*4), np.rint(b*4)) if field == "observability_gap" else (a, b)
                labels = np.arange(int(min(aa.min(), bb.min())), int(max(aa.max(), bb.max()))+1)
                if len(labels) >= 2:
                    kappa = cohen_kappa_score(aa, bb, labels=labels, weights="quadratic")
            tolerance = .125 if field == "observability_gap" else 0
            exact = a == b
            n_in_scope = int(keep.sum())
            n_abstained = n_in_scope - n
            rows.append(dict(scope=scope, comparison=comparison, field=field,
                             n_scored=n, n_abstained=n_abstained,
                             n=n, n_in_scope=n_in_scope, n_excluded=n_abstained,
                             n_exact=int(exact.sum()), exact_agreement=exact.mean() if n else np.nan,
                             agreement_within_tolerance=(abs(a-b) <= tolerance).mean() if n else np.nan,
                             tolerance=tolerance, spearman=spearman, quadratic_weighted_kappa=kappa,
                             mae=abs(a-b).mean() if n else np.nan))
    return rows


def abstention_counts(reviewers, scopes):
    rows = []
    for reviewer, labels in reviewers.items():
        for scope in ["all", *sorted(scopes.unique())]:
            selected = labels if scope == "all" else labels.loc[scopes.eq(scope)]
            for field, count in selected.notna().sum().items():
                rows.append(dict(scope=scope, annotator=reviewer, field=field,
                                 n_in_scope=len(selected), n_scored=int(count),
                                 n_abstained=len(selected)-int(count)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--adjudicated", type=Path)
    protocol.add_argument("--agreement-only", action="store_true",
                          help="Score first-pass labels and abstentions without producing consensus artifacts.")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.audit_dir
    inputs = {"automatic_reference": args.audit_dir/"automatic_reference_keep_blind.csv",
              "template_A": args.audit_dir/"annotator_A.csv", "template_B": args.audit_dir/"annotator_B.csv",
              "annotator_A": args.a or args.audit_dir/"annotator_A.csv",
              "annotator_B": args.b or args.audit_dir/"annotator_B.csv"}
    automatic = indexed_csv(inputs["automatic_reference"])
    automatic[FIELDS] = automatic[FIELDS].apply(pd.to_numeric, errors="raise")
    if automatic[FIELDS].isna().any().any():
        raise ValueError("Missing automatic reference labels")
    idx = automatic.index
    a, notes_a = read_form(inputs["annotator_A"], idx, template=inputs["template_A"], allow_missing=True)
    b, notes_b = read_form(inputs["annotator_B"], idx, template=inputs["template_B"], allow_missing=True)
    reviewers = {"A": a, "B": b}
    if not all(form.scope.reindex(idx).equals(automatic.scope) for form in
               (indexed_csv(inputs["template_A"]), indexed_csv(inputs["template_B"]))):
        raise ValueError("Annotation scope differs from the automatic reference")
    rows = (scores(a,b,automatic.scope,"independent_A_vs_B") +
            scores(a,automatic,automatic.scope,"A_vs_auto") +
            scores(b,automatic,automatic.scope,"B_vs_auto"))
    agree = a.notna() & b.notna() & a.eq(b)
    pending = idx[~agree.all(axis=1)]
    gold_ready = not args.agreement_only and (args.adjudicated is not None or not len(pending))
    if gold_ready:
        gold = a.copy()
        if len(pending):
            final_labels, _ = read_form(args.adjudicated, pending)
            changed = final_labels.ne(a.loc[pending]) & agree.loc[pending]
            if changed.any().any():
                raise ValueError("Adjudication changed previously agreed labels")
            gold.loc[pending] = final_labels
            inputs["adjudicated"] = args.adjudicated
        rows.extend(scores(gold, automatic, automatic.scope, "gold_vs_auto"))
    out.mkdir(parents=True, exist_ok=True)
    joined = automatic[["scope"]].join(a.add_suffix("_A")).join(b.add_suffix("_B"))
    joined.to_csv(out/"paired_labels.csv", encoding="utf-8-sig")
    missing_rows = []
    for who, labels, notes in (("A", a, notes_a), ("B", b, notes_b)):
        for audit_id, field in labels.isna().stack().loc[lambda values: values].index:
            missing_rows.append(dict(audit_id=audit_id, scope=automatic.at[audit_id,"scope"],
                                     annotator=who, field=field, evidence_notes=notes.at[audit_id]))
    pd.DataFrame(missing_rows, columns=["audit_id","scope","annotator","field","evidence_notes"]).to_csv(
        out/"missing_annotations.csv", index=False, encoding="utf-8-sig")
    if len(pending) and not args.agreement_only:
        issues = joined.loc[pending].copy()
        issues["fields_to_review"] = (~agree.loc[pending]).apply(
            lambda record: "|".join(record.index[record]), axis=1)
        issues.join(notes_a.rename("notes_A")).join(notes_b.rename("notes_B")).to_csv(
            out/"disagreements_for_adjudication.csv", encoding="utf-8-sig")
        a.where(agree).loc[pending].assign(evidence_notes="").to_csv(
            out/"adjudication_template.csv", encoding="utf-8-sig")
    elif not args.agreement_only:
        for name in ("disagreements_for_adjudication.csv", "adjudication_template.csv"):
            (out/name).unlink(missing_ok=True)
    if gold_ready:
        gold.to_csv(out/"human_gold_labels.csv")
    elif not args.agreement_only:
        (out/"human_gold_labels.csv").unlink(missing_ok=True)
    pd.DataFrame(rows).to_csv(out/"agreement.csv", index=False)
    abstention_counts(reviewers, automatic.scope).to_csv(out/"abstention_by_field.csv", index=False)
    both_present = a.notna() & b.notna()
    abstention_tasks = {who: int(labels.isna().any(axis=1).sum()) for who, labels in reviewers.items()}
    summary = {
        "n_tasks": len(idx), "n_fields": len(FIELDS), "n_reviewers": 2,
        "all_four_labels_present": int(both_present.all(axis=1).sum()),
        "all_four_labels_identical": int(agree.all(axis=1).sum()),
        "n_tasks_with_disagreement_or_abstention": len(pending),
        "n_tasks_for_adjudication": 0 if args.agreement_only else len(pending),
        "jointly_labeled_field_disagreements": int((both_present & ~agree).sum().sum()),
        "unresolved_fields": int((~agree).sum().sum()),
        "missing_labels": {who: labels.isna().sum().to_dict() for who, labels in reviewers.items()},
        "tasks_with_abstention": abstention_tasks,
        "abstention_task_rate": {who: count/len(idx) for who, count in abstention_tasks.items()},
        "agreement_only": args.agreement_only,
        "gold_labels_available": gold_ready,
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()},
    }
    (out/"annotation_validation.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
