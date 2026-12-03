#!/usr/bin/env python
"""Integrate the audited CSVs into the active AAAI LaTeX sources."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/dtdi_reviewer_20261201"
BASE = ROOT.parent / "paper_original_thrust_light_final"
NAMES = dict(swebench="SWE-bench", agentdojo="AgentDojo", terminalbench="Terminal-Bench",
             workarena="WorkArena", webarena="WebArena", visualwebarena="VisualWebArena",
             assistantbench="AssistantBench")
CANONICAL = dict(swebench_verified="SWE-bench Verified", agentdojo="AgentDojo", workarena="WorkArena",
                 terminalbench="Terminal-Bench 2.0", assistantbench="AssistantBench",
                 webarena_verified="WebArena-Verified", miniwob="MiniWoB")
DENSE = ("swebench", "agentdojo", "terminalbench")
MODES = ("structural", "text", "combined")
AUDIT_FIELDS = {"dependency_depth":"Dependency depth", "min_required_steps":"Minimum steps",
                "observability_gap":"Observability gap", "num_constraints":"Constraint count"}
END = r" \\"
FIGURES = ("fig_profiles_canonical_ultraclear", "fig_predictivity_raw_nested_ultraclear",
           "fig_monotonicity_canonical_ultraclear", "fig_external_proxies_ultraclear",
           "fig_permutation_importance_ultraclear", "fig_framework_final_ultraclear")


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def rows(table):
    return "\n".join(" & ".join(map(str, row)) + END for row in table)


def table(label, caption, headers, body, wide=True):
    env = "table*" if wide else "table"
    cols = "l" + "r"*(len(headers)-1)
    return (f"\\begin{{{env}}}[t]\n\\centering\\small\n"
            f"\\setlength{{\\tabcolsep}}{{3.5pt}}\n\\caption{{{caption}}}\n"
            f"\\label{{tab:{label}}}\n\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n"
            f"\\toprule\n{rows([headers])}\n\\midrule\n{rows(body)}\n\\bottomrule\n"
            f"\\end{{tabular}}\n\\end{{{env}}}\n")


def replace_table(text, label, content=""):
    pattern = rf"\\begin\{{table\*?\}}\[[^]]+\](?:(?!\\end\{{table\*?\}}).)*?\\label\{{tab:{label}\}}.*?\\end\{{table\*?\}}"
    updated, count = re.subn(pattern, lambda _: content.strip(), text, count=1, flags=re.S)
    if count != 1:
        raise ValueError(f"Missing manuscript table {label}")
    return updated


def between(text, start, end, new):
    return text[:text.index(start)] + new.strip() + "\n\n" + text[text.index(end):]


def exact_replace(text, before, after):
    if before not in text:
        raise ValueError(f"Missing manuscript text {before[:80]}")
    return text.replace(before, after)


class Revision:
    def __init__(self, path, human_results=None):
        self.path = path
        self.metrics = self.csv("nested_metrics.csv").set_index(["study","target_name","split","modality"])
        self.fixed = self.csv("P0_scalar_directional_metrics.csv").query("method == 'full_atdi'").set_index("scope")
        self.noise = self.csv("noise_ceiling.csv").set_index("scope")
        self.profile = self.csv("canonical_profile_primary.csv").set_index("benchmark")
        self.vwa = self.csv("vwa_sensitivity.csv").set_index("analysis")
        self.vwa_audit = json.loads((path/"vwa_audit.json").read_text())
        self.human = self.csv("P1_human_difficulty_proxy.csv").set_index("external_proxy")
        self.mono = self.csv("P0_capability_monotonicity_summary.csv").set_index("scope")
        self.rasch = self.csv("rasch_diagnostics.csv").set_index(["scope","panel"])
        self.subsets = self.csv("P0_subset_primary_atdi_stratified.csv")
        self.cohorts = {rec["study"]: rec for rec in json.loads((path/"agentdojo_cohorts.json").read_text())}
        self.audit_agreement = None
        if human_results is not None:
            metrics = pd.read_csv(human_results/"agreement.csv")
            self.audit_scores = metrics.set_index(["scope", "comparison", "field"])
            if not self.audit_scores.index.is_unique:
                raise ValueError("Duplicate human-audit result keys")
            self.audit_agreement = self.audit_scores.loc["all"]
            self.audit_validation = json.loads((human_results/"annotation_validation.json").read_text())

    def main_audit_summary(self):
        labels = self.audit_agreement.loc["independent_A_vs_B"]
        kappa = labels.quadratic_weighted_kappa
        audit = self.audit_validation
        summary = (rf"Two reviewers returned forms for {audit['n_tasks']} sampled tasks. "
                rf"Human agreement ranged from {100*labels.exact_agreement.min():.0f}\% to "
                rf"{100*labels.exact_agreement.max():.0f}\% exact "
                rf"(quadratic-weighted $\kappa$ from {kappa.min():.3f} to {kappa.max():.3f}). ")
        if audit.get("agreement_only"):
            count = audit["tasks_with_abstention"]["B"]
            rate = audit["abstention_task_rate"]["B"]
            summary += (rf"Reviewer B abstained on at least one field in {count}/{audit['n_tasks']} tasks "
                        rf"({100*rate:.1f}\%) due to unavailable task context. ")
        return summary + ("Appendix L reports field-level and benchmark-specific agreement "
                          "with the automated extractor.")

    def audit_scope_correlations(self):
        body = []
        scopes = self.audit_scores.index.unique(level="scope")
        for scope in sorted(set(scopes) - {"all"}):
            scores = self.audit_scores.loc[scope]
            row = [NAMES[scope.rsplit("/", 1)[-1]], int(scores.n_in_scope.iloc[0])]
            for field in AUDIT_FIELDS:
                a, b = [scores.loc[(f"{who}_vs_auto",field), "spearman"] for who in ("A","B")]
                row.append("/".join("--" if pd.isna(value) else fmt(value) for value in (a,b)))
            body.append(row)
        return table("human-agreement-by-scope",
                     r"Spearman $\rho$ against automatic extraction by benchmark. Entries are A/B. "
                     r"Each correlation uses available labels for that field. "
                     r"A dash denotes an undefined correlation, typically from a constant feature.",
                     ["Benchmark","Tasks", "Depth","Steps","Observability","Constraints"], body)

    def appendix_audit_results(self):
        scores = self.audit_agreement
        audit = self.audit_validation
        items = []
        pct = lambda value: f"{100*value:.1f}"
        for field, name in AUDIT_FIELDS.items():
            pair = scores.loc[("independent_A_vs_B",field)]
            a, b = [scores.loc[(f"{who}_vs_auto",field)] for who in ("A","B")]
            items.append([name, int(pair.n), int(pair.n_in_scope-pair.n), pct(pair.exact_agreement),
                          fmt(pair.spearman), fmt(pair.quadratic_weighted_kappa),
                          f"{pct(a.exact_agreement)}/{pct(b.exact_agreement)}",
                          f"{fmt(a.spearman)}/{fmt(b.spearman)}"])
        audit_table = table("human-agreement",
            r"Field-level audit on 88 sampled tasks. Human--human columns use pairwise available values. "
            r"A/B vs.\ auto reports each reviewer separately. A contributes 88 labels per field. "
            r"B contributes the same per-field counts as the human--human comparisons.",
            ["Field",r"Paired $n$","Abstained",r"A--B exact \%",r"A--B $\rho$",r"A--B $\kappa_w$",
             r"A/B vs.\ auto exact \%",r"A/B vs.\ auto $\rho$"],items)
        a = scores.loc[("A_vs_auto","observability_gap")]
        b = scores.loc[("B_vs_auto","observability_gap")]
        missing = sum(sum(counts.values()) for counts in audit["missing_labels"].values())
        text = (rf"Both forms covered all {audit['n_tasks']} sampled task IDs. "
                rf"The {missing} blank values have written explanations about unavailable task context. ")
        if audit.get("agreement_only"):
            count = audit["tasks_with_abstention"]["B"]
            rate = audit["abstention_task_rate"]["B"]
            text = (rf"Reviewer A supplied all labels. Reviewer B followed the abstention rule on "
                    rf"{count}/{audit['n_tasks']} tasks ({pct(rate)}\%), leaving {missing} field cells blank. "
                    rf"The notes identify missing images, browser state, file contents, or task records. "
                    rf"These documented abstentions show how missing context can limit judgments from "
                    rf"static specifications. We report the frozen first-pass labels and keep abstentions "
                    rf"as missing. ")
        text += (rf"Comparisons use pairwise available labels separately for each field. "
                 rf"For observability, the automatic values in this sample were 0.40 and 0.65, "
                rf"both outside the human response grid. Exact automatic--human agreement is therefore "
                rf"zero by construction. Within 0.125, agreement is {pct(a.agreement_within_tolerance)}\% "
                 rf"for A and {pct(b.agreement_within_tolerance)}\% for B. "
                 rf"Table~\ref{{tab:human-agreement-by-scope}} gives the benchmark-specific correlations. "
                 rf"The released CSVs report pair counts for all comparisons and abstentions by reviewer, "
                 rf"benchmark, and field.")
        return audit_table + "\n" + self.audit_scope_correlations() + "\n" + text

    def csv(self, name):
        return pd.read_csv(self.path/name)

    def m(self, study, modality="structural", split="random", target="failure_rate"):
        return self.metrics.loc[(study,target,split,modality)]

    def profile_rows(self, supplement):
        descriptions = ["code localization / repair", "tool use and safety", "enterprise workflows",
                        "terminal / OS operation", "open-web retrieval", "web navigation", "primitive GUI control"]
        raw = [500,726,19915,89,214,812,253]
        for (scope, label), count, desc in zip(CANONICAL.items(), raw, descriptions):
            item = self.profile.loc[scope]
            row = [label, *([f"{count:,}"] if supplement else []), f"{int(item.n):,}", int(item.domains),
                   int(item.families), fmt(item.mean_atdi, 2 if supplement else 1)]
            yield [*row, *[f"{int(item[b]):,}" for b in ("easy","medium","hard","extreme")],
                   *([] if supplement else [desc])]

    def headline(self):
        items = []
        for scope, name in NAMES.items():
            f, n = self.fixed.loc[scope], self.noise.loc[scope]
            mark = r"$^\dagger$" if scope not in DENSE else ""
            if scope == "visualwebarena":
                mark += r"$^\ddagger$"
            ceiling = fmt(n.table_ceiling) + (r"$^*$" if scope in ("terminalbench","visualwebarena") else "")
            items.append([name+mark, int(f.n), int(n.n_runs), fmt(f.raw_auroc), fmt(f.spearman),
                          *[fmt(self.m(scope, mode).r2) for mode in MODES], ceiling])
        caption = (r"Within-scope failure-rate prediction. $^\dagger$Exploratory web scopes. "
                   r"$^\ddagger$VisualWebArena counts 200 configuration records for 100 official tasks. "
                   r"The noise ceiling is an exchangeable-run estimate. $^*$Terminal-Bench uses bounded fractional "
                   r"cells and VisualWebArena uses the all-task Jeffreys estimate (Appendix M).")
        return table("prediction", caption, [r"Scope","Units","Runs",r"\atdi{} AUC",r"\atdi{} $\rho$",
                     r"Struct. $R^2$",r"Text $R^2$",r"Both $R^2$",r"Ceiling $R^2$"], items)

    def regression(self, label):
        items = [[name, *[fmt(self.m(scope, mode)[field]) for mode in MODES for field in ("r2","rmse","spearman")]]
                 for scope,name in NAMES.items()]
        return table(label, "Random-task nested Ridge prediction of observed failure rates. Metrics use averaged outer predictions.",
                     ["Scope",r"Struct. $R^2$","RMSE",r"$\rho$",r"Text $R^2$","RMSE",r"$\rho$",
                      r"Both $R^2$","RMSE",r"$\rho$"], items)

    def auc(self, label):
        items = [[name, fmt(self.fixed.loc[scope].positive_prevalence*100,1), fmt(self.fixed.loc[scope].raw_auroc),
                  *[fmt(self.m(scope,m).auroc) for m in MODES]] for scope,name in NAMES.items()]
        return table(label, "Direction-preserving AUROC of fixed scores and OOF rate predictions against exact top-quartile labels.",
                     ["Scope",r"Pos. \%",r"\atdi{}","Structural","Text","Combined"],items,False)

    def fixed_table(self):
        items = []
        for scope,name in NAMES.items():
            x = self.fixed.loc[scope]
            items.append([name,int(x.n),fmt(x.positive_prevalence*100,1),
                          f"{x.raw_auroc:.3f} [{x.raw_auroc_lo:.3f}, {x.raw_auroc_hi:.3f}]",
                          f"{x.spearman:.3f} [{x.spearman_lo:.3f}, {x.spearman_hi:.3f}]"])
        return table("fixed", "Fixed ATDI with 95\% task-record bootstrap intervals. VisualWebArena intervals treat "
                     "configuration records as rows. Appendix C reports the task-level sensitivity.",
                     ["Scope","Units",r"Pos. \%","Raw AUROC",r"Spearman $\rho$"],items)

    def payload(self, label, all_cohorts):
        items = []
        configs = [
            ("agentdojo_all_full","All, original",71), ("agentdojo_all_stripped","All, stripped",71),
            ("agentdojo_security_full","Security, original",44), ("agentdojo_security_stripped","Security, stripped",44),
            ("agentdojo_utility_full","Utility",27),
            ("agentdojo_security_common_runs","Security, common runs",self.cohorts["agentdojo_security_common_runs"]["runs"]),
            ("agentdojo_utility_common_runs","Utility, common runs",self.cohorts["agentdojo_utility_common_runs"]["runs"]),
        ]
        if all_cohorts:
            configs.extend((key,f"Exact-mask cohort {key[-1]}", item["runs"])
                           for key,item in self.cohorts.items() if "exact_run" in key)
        for study, name, runs in configs:
            items.append([name,int(self.m(study,split="base_group").n_tasks),runs,
                          *[fmt(self.m(study,mode,"base_group").r2) for mode in MODES]])
        items.append(["Cross-type common",726,0,"--","--","--"])
        caption = (r"AgentDojo nested $R^2$ with suite $\times$ base-user-task groups kept intact in both CV levels. "
                   r"Common-run and exact-mask rows use stripped features. Original rows count the union of observed runs.")
        return table(label, caption, ["Scope","Tasks","Runs","Struct.","Text","Both"],items,False)

    def grouped(self, label):
        items=[]
        for scope in DENSE:
            rate = [fmt(self.m(scope,split=split).r2) for split in ("random","cv_group")]
            beta = [fmt(self.m(f"{scope}_rasch_archived",split=split,target="rasch_difficulty").r2)
                    for split in ("random","cv_group")]
            items.append([NAMES[scope],*rate,*beta])
        return table(label, r"Structural $R^2$ for raw failure $r_i$ and frozen-cohort Rasch difficulty $\beta_i$. "
                     r"Groups are repository, suite $\times$ base user task, and official task category, respectively.",
                     ["Scope",r"$r_i$ rand.",r"$r_i$ group",r"$\beta_i$ rand.",r"$\beta_i$ group"],items,False)

    def human_table(self, label):
        items = [[rating.capitalize(),int(self.human.loc[rating+"_difficulty"].n),
                  fmt(self.human.loc[rating+"_difficulty"].spearman),
                  f"{self.human.loc[rating+'_difficulty'].p_value:.2g}"] for rating in ("overall","visual","reasoning")]
        return table(label, "VisualWebArena human difficulty ratings on original configurations. "
                     "Nominal $p$ values treat tasks as independent.",
                     ["Rating","Tasks",r"Spearman $\rho$",r"$p$"],items,False)

    def source_table(self):
        p = self.csv("feature_provenance_summary.csv")
        counts = p.groupby(["scope","source"]).cells.sum().unstack(fill_value=0)
        cols = ["benchmark_adapter","generic_text_parser","generic_deterministic_fallback","fixed_default","deterministic_derived"]
        scopes = ["swebench_verified","agentdojo","terminalbench","workarena","assistantbench","webarena_verified","miniwob","web/visualwebarena"]
        names = ["SWE-bench","AgentDojo",r"Terminal-Bench$^*$","WorkArena",
                 "AssistantBench","WebArena-Verified","MiniWoB",r"Web slices$^*$"]
        items=[]
        for scope, label in zip(scopes,names):
            values = counts.loc[scope].reindex(cols,fill_value=0)
            n = int(values.sum()/23)
            items.append([label,*[f"{value/n:.0f}" for value in values]])
        compact = table("provenance", r"Fields per task. Lexical, completion and default columns are ParseText paths. "
                        r"Derived columns are composites. $^*$Rule-completed.",
                        ["Input","Adapt.","Lex.","Comp.","Def.","Der."],items,False)
        return (compact.replace(r"\begin{table}[t]",r"\par\noindent\begin{minipage}{\columnwidth}")
                .replace(r"\caption{",r"\captionof{table}{")
                .replace(r"\end{table}",r"\end{minipage}\par"))

    def vwa_text(self):
        a = self.vwa_audit
        v = self.vwa
        items=[]
        for idx,name in (("vwa_archived_rows","200 archived rows, pair held out"),
                         ("vwa_200_goal_cleaned_grouped","200 clean goal rows, pair held out"),
                         ("vwa_original_only","Original configuration"),
                         ("vwa_resized_only","Resized configuration"),
                         ("vwa_100_pooled","100 pooled official tasks"),
                         ("vwa_100_template_grouped","100 tasks, template held out"),
                         ("vwa_one_per_template","One task per template")):
            r = v.loc[idx]
            items.append([name,int(r.n_tasks),fmt(r.structural_r2),fmt(r.structural_oof_auroc),fmt(r.atdi_auroc)])
        paragraph = (rf"\paragraph{{VisualWebArena validation units.}} "
                     rf"The 200 AgentRewardBench IDs map to 100 official tasks, each with original and resized configurations. "
                     rf"All paired goals agree after removing trajectory-rendering image annotations. Across official task IDs we "
                     rf"found {a['templates']} site-specific template IDs and {a['shared_image_references']} reused official "
                     rf"image references among {a['image_tasks']} image-bearing tasks. Original/resized pairs share the same official image specification when present. "
                     rf"The shared-reference count uses paths from the released configuration metadata. "
                     rf"Run identity and configuration covary: one run column uses original images and two use resized images. "
                     rf"No task--run cell contains multiple experiment IDs. The pooled rate averages the three published outcomes per official task. "
                     rf"The one-per-template estimate keeps the lowest official task ID in each template. "
                     rf"The task and template sensitivity analyses use official goal text stripped of rendering paths. Their AUROCs use each analysis's own exact top-quartile labels.")
        audit_table = table("vwa-audit","VisualWebArena identity and template sensitivity.",
                            ["Validation unit","Units",r"Struct. $R^2$","Struct. AUC",r"\atdi{} AUC"],items)
        audit_table = audit_table.replace(r"\caption{",r"\caption*{").replace(r"\label{tab:vwa-audit}"+"\n","")
        return paragraph + "\n\n" + audit_table

    def subsets_table(self):
        items = []
        for record in self.subsets.itertuples():
            items.append([NAMES[record.scope],record.k,fmt(record.method_spearman_mean,4),
                          fmt(record.random_spearman_mean,4),fmt(record.paired_delta_mean,4),
                          f"[{record.paired_delta_ci_lo:.4f}, {record.paired_delta_ci_hi:.4f}]",
                          fmt(record.paired_permutation_p_holm)])
        return table("subset","Matched-seed ATDI-stratified sampling versus uniform random. Intervals are paired "
                     "95\% bootstraps across seeds.",["Scope","$k$",r"\atdi{} mean","Random mean",
                             r"Paired $\Delta$","95\% CI","Holm $p$"],items)

    def cases(self):
        f = self.csv("swe_clean_task_scores.csv.gz")
        f = f.set_index(f.task_id.str.rsplit("::", n=1).str[-1], verify_integrity=True)
        ids = ("django__django-11087","django__django-11820","scikit-learn__scikit-learn-14141")
        lines=[]
        for task in ids:
            item = f.loc[task]
            name = task.replace("_",r"\_")
            lines.append(rf"\textsc{{{name}}} scores {item.atdi_score:.1f} ({item.difficulty_bin}), with "
                         rf"{int(item.instruction_length_tokens):,} tokens, {int(item.num_constraints)} rule-counted constraints, "
                         rf"{int(item.min_required_steps)} estimated steps, and depth {int(item.dependency_depth)}. "
                         rf"It fails in {round(item.failure_rate*134)} of 134 runs.")
        return " ".join(lines)

    def rasch_text(self, appendix=False):
        a = self.rasch.loc[("agentdojo","archived")]
        t = self.rasch.loc[("terminalbench","archived")]
        paragraph = (rf"\paragraph{{Ability-adjusted difficulty.}} "
                     rf"With a common complete run panel, Rasch $\beta_i$ is strictly increasing in $r_i$, "
                     rf"so $\rho(r_i,\beta_i)=1.000$ at the mathematical optimum. "
                     rf"This applies to SWE-bench and the {int(t.complete_runs)}-run complete Terminal-Bench panel. "
                     rf"The full Terminal-Bench archive is 95.9\% observed and its empirical "
                     rf"$\rho(r_i,\beta_i)$ rounds to {t.rho_raw_beta:.3f}. "
                     rf"AgentDojo is 53.5\% observed, with 26--27 runs per utility task and 39--44 per security task "
                     rf"from disjoint pools. Its ATDI association after Rasch adjustment "
                     rf"($\rho(s_i,\beta_i)={a.rho_atdi_beta:.3f}$ under the refit scale and 0.241 under the earlier scale) "
                     rf"depends on the observation mask and cohort overlap. "
                     rf"Table~\ref{{tab:grouped}} reports nested structural prediction of the fitted $\beta_i$ targets.")
        if not appendix:
            return paragraph
        equations = r"""
Given fixed run abilities $\theta_a$, define failure probability
$\sigma(\beta_i-\theta_a)$ with success odds $\exp(\theta_a-\beta_i)$.
For a complete panel with $M$ runs, the penalized item score equation is
\[
 M r_i=\sum_{a=1}^M \sigma(\beta_i-\theta_a)+\lambda\beta_i,
 \qquad \lambda=10^{-4}.
\]
The right-hand side has positive derivative and is common to all items.
Equal failure rates yield equal item difficulties. For the common-panel
check we solve the monotone score equation directly with frozen abilities,
rounding raw rates to 12 decimal places to remove numerical tie artifacts.
The observed-panel fit uses archived cells with fractional Bernoulli
cross-entropy for Terminal-Bench. For a varying mask both the sum and
its size can differ across items, so the complete-panel identity does
not extend to the archived matrix.
"""
        items = []
        for (scope,panel), rec in self.rasch.iterrows():
            items.append([NAMES[scope],"Archive" if panel == "archived" else "Complete", int(rec.n_runs), fmt(rec.rho_raw_beta),
                          fmt(rec.rho_atdi_raw), fmt(rec.rho_atdi_beta)])
        return (paragraph.replace(r"Table~\ref{tab:grouped}",r"Table~\ref{tab:grouped-s}")
                +"\n\n"+equations+"\n"+table("rasch-diagnostics",
                "Rasch correlations on the observed archive and complete Terminal-Bench run panel.",
                ["Scope","Panel","$M$",r"$\rho(r,\beta)$",r"$\rho(s,r)$",r"$\rho(s,\beta)$"],items,False)
                +r"""
The historical AgentDojo calibration yielded $\rho(s,\beta)=0.241$.
The current values use the pooled scale refit after the input repairs.
Structural prediction is evaluated out of fold against difficulty targets
fitted once to the archived cohort. The test target therefore retains the
cohort and the uncertainty of its fit.
""")

    def main_text(self, tex):
        tex = tex.replace("positively associated with failure on code, tool-safety, and enterprise-workflow scopes",
                          "predictive on the tool-safety scope and weak on clean code repair")
        tex = tex.replace("human difficulty ratings and human-produced patch complexity", "VisualWebArena human difficulty ratings")
        tex = tex.replace("its direction is consistent across most code and safety runs", "its direction varies across code, safety, and terminal runs")
        tex = tex.replace(" plus its human-written gold patches", "")
        tex = tex.replace(r"\Y\in\{0,1\}",r"\Y\in[0,1]")
        tex = tex.replace(r"\sum_j w_j\tilde z_{ij}\big)\big/\big(\sum_j w_j\big)",
                          r"\sum_j w_j\tilde z_{ij}+0.035(1-\tilde c_i)\big)\big/(1.315)")
        tex = tex.replace("Section~6 tests this judgment", "The supplement tests this judgment")
        tex = tex.replace("inner $3$-fold selection of learner family and hyperparameters. Classification folds are stratified; regression uses shuffled K-folds.",
                          "inner $3$-fold selection of Ridge regularization. Grouping applies to both CV levels in held-out analyses.")
        tex = tex.replace("nested-CV structural, text, combined, and metadata predictors",
                          "nested-CV structural, text, and combined predictors")
        tex = tex.replace("across families with disjoint run sets?", "across held-out task families?")
        tex = tex.replace(r"our audited $19$-feature representation",
                          r"our audited $23$-field representation, of which $19$ fields receive fixed weights")
        tex = tex.replace(r"it contributes $200$ task IDs and $300$ observed cells over three run columns",
                          r"it contributes $200$ configurations of $100$ official tasks and $300$ observed cells over three run columns")
        tex = tex.replace("VisualWebArena $200/300/3$", "VisualWebArena $200/300/3$ (100 original and 100 resized configurations of the same official tasks)")
        tex = tex.replace("Outcomes come from four public sources:", "Terminal-Bench includes archived fractional trial averages. Outcomes come from four public sources:")
        profile = table("composition","Structural composition on the canonical pool with the pooled scale refit after input repair.",
                        ["Benchmark","$n$","Domains","Families",r"$\bar{s}$","Easy","Medium","Hard","Extreme","Regime"],
                        self.profile_rows(False))
        tex = replace_table(tex,"composition",profile)
        tex = between(tex,r"\paragraph{\RQ{1}",r"\paragraph{\RQ{2}",
                      r"""\paragraph{\RQ{1}: benchmarks occupy different structural regimes.}
The corrected pooled scale still yields distinct structural profiles (Table~\ref{tab:composition}
and Figure~\ref{fig:profiles}). Recomputing the SWE-bench features and reference percentiles
changes the code-repair profile. These scores summarize the audited task input representation.""")
        swe = self.m("swebench")
        group = self.m("swebench",split="cv_group")
        agent = self.m("agentdojo")
        headline = (rf"\paragraph{{\RQ{{2}}: how much can static structure explain?}} "
            rf"We excluded solution-derived patch and test-patch features and appended hints from SWE-bench, "
            rf"then rebuilt the features, pooled scale, predictions, and downstream diagnostics. "
            rf"Structural $R^2$ is {swe.r2:.3f} for random task splits and {group.r2:.3f} under repository holdout. "
            rf"The earlier random-task result of 0.118 used the affected features. The original repository result "
            rf"was 0.095 under multi-learner selection, and the matched Ridge rerun of the old inputs gave 0.077. "
            rf"AgentDojo reaches {agent.r2:.3f} on random tasks, with construction sensitivity below. "
            rf"The four 3--4-run web slices are exploratory. In VisualWebArena, folding 200 configuration records "
            rf"into 100 underlying tasks changes structural $R^2$ and AUROC (Appendix C)."
            +"\n\n"+"\n".join([self.headline(),self.regression("regression"),self.auc("directional")]))
        tex = between(tex,r"\paragraph{\RQ{2}",r"\paragraph{\RQ{3}",headline)
        table6 = self.payload("payload",False)
        table7 = self.grouped("grouped")
        table8 = self.human_table("human")
        replaced = self.m("agentdojo_all_stripped",split="base_group")
        original = self.m("agentdojo_all_full",split="base_group")
        ado = (rf"\paragraph{{\RQ{{3}}: is the structural signal genuine, or an artifact?}} "
               rf"AgentDojo contains 97 utility tasks and 629 security cases. We replace each security case's "
               rf"text and structural fields with those of its base user task while retaining task IDs and outcomes. "
               rf"With both CV levels grouped by suite and base user task, structural $R^2$ falls from "
               rf"{original.r2:.3f} to {replaced.r2:.3f}. Utility and security configurations share zero run columns. "
               rf"Table~\ref{{tab:payload}} reports separate complete panels within each task type. "
               rf"The observation pattern limits cross-type comparisons."+"\n\n"+
               self.rasch_text()+"\n\n"+table6+"\n"+table7+"\n"+table8)
        tex = between(tex,r"\paragraph{\RQ{3}",r"\begin{figure*}[t]"+"\n"+r"    \centering"+"\n"+r"    \includegraphics[width=0.82",ado)
        tex = re.sub(r"\\caption\{Per-run Spearman between canonical structural difficulty[^\n]+",lambda _:(
            r"\caption{Per-run Spearman between the corrected static score and failure. Mean correlations are "
            +"/".join(f"{self.mono.loc[s].mean_spearman:.3f}" for s in DENSE)
            +r" in SWE-bench, AgentDojo, and Terminal-Bench, respectively.}"),tex)
        tex = re.sub(r"\\caption\{\\textbf\{Convergent-validity proxies\.\}[^\n]+",
                     lambda _:r"\caption{VisualWebArena human difficulty ratings and their Spearman correlations with the static score.}",tex)
        tex = re.sub(
            r"\\begin\{figure\*\}\[t\](?=\s+\\centering\s+\\includegraphics\[width=0.86)",
            lambda _:r"\begin{figure}[tb]", tex)
        tex = tex.replace(r"\includegraphics[width=0.86\textwidth]{figures/fig_external_proxies_ultraclear.pdf}",
                          r"\includegraphics[width=\columnwidth]{figures/fig_external_proxies_ultraclear.pdf}")
        tex = tex.replace(r"\label{fig:external}"+"\n"+r"\end{figure*}",
                          r"\label{fig:external}"+"\n"+r"\end{figure}")
        tex = between(tex,"Three convergent checks",r"\paragraph{\RQ{4}",
                      r"""Run-level associations and human ratings provide two views of the fixed score
(Figures~\ref{fig:mono}--\ref{fig:external}). Table~\ref{tab:human} reports the ratings
on the 100 VisualWebArena original configurations. The supplementary worked
cases show the range of SWE-bench structural proxies after the input repair.""")
        best = self.subsets[self.subsets.scope.eq("swebench")]
        ma = self.csv("P0_subset_matched_summary.csv").query("scope == 'swebench' and k == 16").set_index("method")
        p = best.paired_permutation_p_holm.min()
        subset_body = (rf"\paragraph{{\RQ{{4}}: can structure-aware subsets preserve benchmark conclusions?}} "
                       rf"We compare \atdi{{}}-stratified and uniform sampling over 500 matched seeds. "
                       rf"On SWE-bench the smallest Holm-adjusted $p$ is {p:.3f}. At $k=16$, score MAE is "
                       rf"{ma.loc['atdi_stratified'].score_mae_mean:.3f} for stratification and "
                       rf"{ma.loc['random'].score_mae_mean:.3f} for uniform sampling. "
                       rf"Appendix H reports all matched comparisons and deterministic controls.")
        tex = between(tex,r"\paragraph{\RQ{4}",r"\section{Discussion",subset_body)
        tex = tex.replace("Code and workflow scopes exhibit intrinsic-structure-aligned signal; terminal, navigation, visual, and open-web scopes expose the empirical limit of the audited static representation; and the safety scope is construction-sensitive.",
                  "Clean code-repair and terminal results show weak static recoverability. Safety results are sensitive to construction, and the four web slices remain exploratory.")
        tex = tex.replace("over our $19$-feature space and candidate learners", "over our structural feature space and the Ridge family")
        tex = tex.replace(r"\bibliography{references}",self.source_table()+r"""
\paragraph{Extraction audit.}
Table~\ref{tab:provenance} gives field counts by extraction path.
Appendix L documents the field-level provenance and independent-review protocol.
The human extraction agreement estimates are pending two completed reviews.
\bibliography{references}
""")
        if self.audit_agreement is not None:
            tex = exact_replace(tex, "The human extraction agreement estimates are pending two completed reviews.",
                                self.main_audit_summary())
        return tex

    def supplement(self, tex):
        tex=tex.replace(r"\begin{document}",r"\renewcommand{\thetable}{S\arabic{table}}"+"\n"+r"\begin{document}")
        tex=tex.replace("All primary classification results", "All discrimination results")
        tex=tex.replace("The instrument extracts the 19 deterministic features in",
                        "The instrument extracts 23 deterministic fields and directly weights the 19 listed in")
        tex=tex.replace(r"100\frac{\sum_j w_j\widetilde{x}_{ij}}{\sum_jw_j}",
                        r"100\frac{\sum_j w_j\widetilde{x}_{ij}+0.035(1-\widetilde c_i)}{1.315}")
        total = [r"\textbf{Total}","22,509","13,879","--","--","--",
                 *[f"{int(self.profile[c].sum()):,}" for c in ("easy","medium","hard","extreme")]]
        tex=replace_table(tex,"canonical",table("canonical","Reference units and their structural profiles after correction. The WorkArena entry counts description groups.",
            ["Benchmark","Raw","Canon.","Domains","Families",r"$\bar{s}$","Easy","Medium","Hard","Extreme"],
            [*self.profile_rows(True),total]))
        tex=between(tex,r"\paragraph{Scaling sensitivity.}",r"\section{C.",
                    r"""\paragraph{Scaling sensitivity.}
The analysis refits pooled, benchmark-balanced, and leave-one-benchmark-out
quantiles on the canonical pool after the corrections. The released profile
CSV gives benchmark means and counts under all three choices.""")
        tex=tex.replace("The four web rows come from the sparse AgentRewardBench matrix;", "The four web rows are exploratory. VisualWebArena counts 200 configuration records of 100 official tasks.")
        tex=tex.replace("matrix; MiniWoB", "matrix. MiniWoB").replace("tasks. MiniWoB", "tasks. MiniWoB")
        tex=between(tex,r"\paragraph{Nested cross-validation.}",r"\section{D.",
                     r"""\paragraph{Nested cross-validation.}
We fit Ridge models on structural fields, word and bigram TF--IDF, or both.
The outer 5-fold splits use seeds 20261025--20261027 and the inner 3-fold
splits choose $\alpha\in\{0.1,1,10,100\}$
by mean squared error.
The standardizer and vocabulary are fit inside the training fold. Grouped
analyses keep each group intact in both CV levels. OOF predictions are
averaged across seeds before computing pooled metrics. AUROC uses the
continuous OOF scores and the exact top-quartile labels. We release
2,000 task-record bootstrap draws for intervals as aggregate quantiles
and 1,000 per-scope random score draws as a reference.""")
        weights=self.csv("weight_sensitivity.csv").query("scope == 'swebench'").set_index("method")
        thresholds=self.csv("threshold_sensitivity.csv").query("scope == 'swebench'").set_index("fraction")
        history=self.csv("swe_original_manuscript_protocol.csv").iloc[0].r2_group_heldout
        matched=self.m("swebench_legacy",split="cv_group").r2
        corrected=self.m("swebench",split="cv_group").r2
        correction=(
            rf"\paragraph{{SWE-bench input correction.}} "
            rf"The original repository-held-out structural $R^2$ was {history:.3f} under the original "
            rf"multi-learner protocol. The Rebuttal's matched Ridge replay gave {matched:.3f} on the old inputs. "
            rf"After removing patch and test-patch feature dependencies and appended hints, the matched "
            rf"repository-held-out estimate is {corrected:.3f}. The signed estimate in Table~\ref{{tab:grouped-s}} "
            rf"uses the corrected inputs. The released CSVs retain all input variants for this historical comparison."
            +"\n\n"+rf"On corrected SWE-bench, default/equal/absolute-PC1 AUROC is "
            rf"({weights.loc['atdi'].auroc:.3f}/{weights.loc['equal'].auroc:.3f}/{weights.loc['abs_pc1'].auroc:.3f}). "
            rf"The raw AUROCs at 50%, one third and 25% positives are "
            rf"({thresholds.loc[.5].auroc:.3f}/{thresholds.loc[1/3].auroc:.3f}/{thresholds.loc[.25].auroc:.3f}). "
            rf"The released sensitivity files report all scopes, cutoff ties, and 200 random weight vectors.")
        content = (self.vwa_text()+"\n\n"+r"\section{D. Direction-Preserving Outcome Results}"+"\n\n"+self.fixed_table()
                   +"\n\n"+r"\section{E. Construction and Missingness Sensitivity}"+"\n\n"+
                   r"""AgentDojo's paired payload ablation replaces each security case's text and complete
numeric vector with those of its base utility task. Fold assignment is grouped by
suite and base-user-task ID. Utility and security outcomes occupy disjoint cohorts.
The mask contains 27,578 of $726\times71$ possible cells. The complete common-run
comparison across all 726 tasks has no eligible runs. The two within-type panels
and four exact observation-mask cohorts use only actually observed cells.
"""
                   +"\n"+self.payload("payload-s",True)+"\n\n"
                   +self.regression("nested-reg")+"\n"+self.auc("nested-auc")+"\n"
                   +self.grouped("grouped-s")+"\n"+correction)
        tex=between(tex,r"\section{D.",r"\section{F.",content)
        tex=between(tex,r"\section{G.",r"\section{H.",r"\section{G. Human Ratings and Run-Level Monotonicity}"
                    +"\n\n"+self.human_table("proxy")+"\n"+
                    r"""Human ratings are VisualWebArena ordinal difficulty judgments. Mean per-run
Spearman correlations and positive-run fractions are computed from the same
refit static scores over the three archived outcome matrices. Runs with fewer
than ten observed tasks are excluded from this diagnostic.""")
        tex=replace_table(tex,"subset",self.subsets_table())
        tex=between(tex,"At $k=16$",r"\section{I.",
                     r"""Score MAE and all deterministic-control empirical tail tests are released with
the matched-seed comparisons. Holm correction is applied within scope and test family.""")
        tex=between(tex,r"\section{I.",r"\section{J.",r"\section{I. Qualitative Cases}"+"\n\n"+self.cases())
        tex=tex.replace("Full\nfold-level and aggregated tables are released.", 
                        "The SWE-bench panel uses the corrected Ridge predictions.\n"
                        "Panels for other scopes use their archived nested-model fits.\n"
                        "Full fold-level SWE-bench results and aggregated tables are released.")
        # Append the new tables after S10 so the numbered result tables stay stable.
        extra = (r"\section{L. Field Provenance and Human Extraction Audit}"+"\n\n"+
                 r"""\texttt{ParseText} denotes the shared deterministic completer, including lexical
matching, rule-based estimates, and fixed defaults. We release per-task,
per-field source labels and counts for each benchmark snapshot and web
slice. In the archived Terminal-Bench snapshot, ParseText supplies all
base numeric fields from instructions or fixed defaults. The web slices
are rule-completed from their trajectory goals. In both, ParseText
estimates steps from token length and depth from estimated steps, counts
constraint keywords, and supplies a fixed observability gap of 0.40.
The SWE-bench and AgentDojo adapters supply steps, depth, and observability.
Their constraint counts use the same shared lexical parser. Adapter values
can themselves be heuristic.

The deterministic 88-task audit stratifies each of six scopes by the fixed
score quartile. It includes 24 terminal tasks, 10 records per web slice,
and 24 AgentDojo utility tasks. Two independent reviewers receive separate
orders with blank labels for dependency depth, minimum steps, observability
gap, and explicit constraints. The frozen codebook and scorer report
exact agreement, Spearman correlation, and quadratic-weighted Cohen's
$\kappa$. Agreement estimates are pending independent completed forms.
"""
                 +"\n\n"+r"\section{M. Repeat-Measurement Noise Ceiling}"+"\n\n"+
                 r"""Let $r_i=p_i+\epsilon_i$, with mean-zero conditionally independent
run sampling noise and exchangeable runs within each task. For $M_i$
binary runs, $\widehat{\mathrm{Var}}(\epsilon_i)=r_i(1-r_i)/(M_i-1)$ when
$M_i\ge2$. For bounded fractional Terminal-Bench cells we use the
within-item sample variance divided by $M_i$. The population $R^2$
of an oracle for $p_i$ against $r_i$ is
\[
1-\frac{\mathbb{E}[\mathrm{Var}(\epsilon_i\mid i)]}{\mathrm{Var}(r_i)}.
\]
We plug in across-task sample variance and average estimated noise
variance, clipping the result to $[0,1]$. For VisualWebArena, half
the configuration records have a single run, so the all-task
estimate uses a Jeffreys $\mathrm{Beta}(1/2,1/2)$ prior. Given $k_i$
failures, its noise term is
$a_i b_i/[M_i(a_i+b_i)(a_i+b_i+1)]$, where
$a_i=k_i+1/2$ and $b_i=M_i-k_i+1/2$.
The two-run-record-only estimate and its bootstrap interval are
released separately. These approximations quantify finite-run
measurement under exchangeability. Repeated model families and
non-random cohort coverage can change the reliability.
"""
                +"\n\n"+r"\section{N. Rasch Target and Observation Masks}"+"\n\n"
                +self.rasch_text(True))
        if self.audit_agreement is not None:
            extra = exact_replace(extra, "Agreement estimates are pending independent completed forms.",
                                  "\n\n"+self.appendix_audit_results())
        return exact_replace(tex,r"\bibliography{references}",extra+"\n\n"+r"\bibliography{references}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--human-results",type=Path)
    parser.add_argument("--paper-out",type=Path,required=True)
    args = parser.parse_args()
    args.paper_out.mkdir(parents=True,exist_ok=True)
    fig_out = args.paper_out/"figures"
    fig_out.mkdir(exist_ok=True)
    model = Revision(args.results, args.human_results)
    for name in ("aaai2027.sty","aaai2027.bst","references.bib","ReproducibilityChecklist.tex"):
        shutil.copy2(args.base/name,args.paper_out/name)
    for kind, render in (("main",model.main_text),("supplement",model.supplement)):
        source = (args.base/f"{kind}.tex").read_text(encoding="utf-8-sig")
        (args.paper_out/f"{kind}.tex").write_text(render(source),encoding="utf-8")
    for name in FIGURES:
        shutil.copy2(args.results/"figures"/f"{name}.pdf",fig_out/f"{name}.pdf")
    print(f"[paper] updated sources and vector figures in {args.paper_out}")


if __name__ == "__main__":
    main()
