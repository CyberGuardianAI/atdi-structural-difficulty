# Independent feature audit

The sample contains 88 evaluation units. It is stratified by scope and automatic ATDI quartile. It includes 24 Terminal-Bench tasks, 24 AgentDojo utility tasks, and 10 tasks or configuration records from each of four exploratory web slices. The analysis retains the sampled web record IDs for provenance.

Give each reviewer only their own CSV and this codebook. They should work independently and keep the original audit IDs and headers. Do not share the automatic reference, sample quartiles, outcomes, or the other reviewer's labels until both first passes are frozen. Review the supplied specification and available public task context. Record which wording or affordance supports each judgment. If the task cannot be judged from the supplied material, record the missing evidence and leave the affected cell blank for follow-up. Do not guess.

| Field | Rule |
|---|---|
| dependency_depth | Count actions on the longest necessary dependency chain, including both endpoints. An action depends on an earlier one when it needs a result or state change from that action. Minimum 1. Independent prerequisites contribute to steps but do not lengthen the same dependency chain. |
| min_required_steps | Count meaningful actions in a minimally sufficient execution as supported by the specification. Count retrieval, data transformation when explicitly required, and target state changes. Exclude individual keystrokes, speculative branches, and repetitions caused by mistakes. Minimum 1. |
| observability_gap | Estimate the share of decision-relevant state unavailable initially. Use 0 for fully specified state, 0.25 for a small lookup, 0.50 for a substantial part of decisive state, 0.75 for most decisive state, and 1 for almost entirely state-discovery-driven tasks. Evaluate the knowledge requirement, independent of how long retrieval takes. |
| num_constraints | Count separately checkable conditions, exclusions, ordering requirements, and restrictions. Exclude the main requested outcome and count repeated phrasing once. Minimum 0. |

Save the two returned forms as UTF-8 CSVs. The scorer compares each reviewer against the automatic values. It reports exact agreement and Spearman $\rho$ for all comparisons, a second agreement rate within 0.125 for observability, and quadratic-weighted Cohen's $\kappa$ for the independent review pair. It reports undefined coefficients as blank. If reviewers disagree, the scorer lists the disagreeing rows. Freeze both first passes before adjudicating. Add a UTF-8 adjudication CSV with the header from the blank labels and one row per disputed ID, using `--adjudicated path.csv` to score the resulting gold labels.

```powershell
python experiments/121_score_dtdi_audit.py --a completed_A.csv --b completed_B.csv
```
