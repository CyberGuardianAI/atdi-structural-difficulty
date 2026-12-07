#!/usr/bin/env python
"""Verify the reviewer results against fold artifacts, expected cohorts and LaTeX."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--paper", type=Path)
    args = parser.parse_args()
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
    if paper:
        for name in ("main","supplement"):
            source = (paper/f"{name}.tex").read_text(encoding="utf-8")
            assert "gold-patch" not in source and "ATDI vs. gold" not in source
            assert "-0.041" in source and "-0.001" in source
            assert (paper/f"{name}.pdf").read_bytes().startswith(b"%PDF")
    print(f"Verified {len(cv)} CV rows, {len(oof)} OOF predictions, group isolation, both SWE histories, "
          "Rasch panels, and VisualWebArena linkage.")


if __name__=="__main__":
    main()
