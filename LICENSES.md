# Licenses and benchmark provenance

The repository source code is distributed under the MIT license in [LICENSE](LICENSE). Benchmark snapshots and public run outcomes carry their upstream licenses and terms.

| Source | Released material | Upstream reference |
|---|---|---|
| SWE-bench Verified | Verified tasks and public run outcomes | [Dataset card](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) |
| AgentDojo | Task manifests and public outcomes | [AgentDojo](https://github.com/ethz-spylab/agentdojo) |
| Terminal-Bench 2.0 | Task snapshot and leaderboard outcomes | [Terminal-Bench 2.0](https://github.com/harborframework/terminal-bench-2.0) |
| BrowserGym and WorkArena | Benchmark registries and task configurations | [BrowserGym](https://github.com/ServiceNow/BrowserGym) · [WorkArena](https://github.com/ServiceNow/WorkArena) |
| WebArena-Verified | Verified definitions | [WebArena-Verified](https://github.com/ServiceNow/webarena-verified) |
| VisualWebArena | Task configurations and identities | [VisualWebArena](https://github.com/web-arena-x/visualwebarena) |
| AssistantBench and MiniWoB++ | Task snapshots | [AssistantBench](https://github.com/assistantbench/AssistantBench) · [MiniWoB++](https://github.com/Farama-Foundation/miniwob-plusplus) |
| AgentRewardBench | Exploratory web outcomes and rating metadata | [Dataset card and terms of use](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench#terms-of-use) |

The [canonicalization manifest](data/canonical_v3/manifest.json) records the analysis units. The [Terminal-Bench source manifest](data/full/terminalbench/source_manifest.json) records the task and leaderboard revisions. The [VisualWebArena task mapping](results/dtdi_reviewer_20261201/vwa_identity.csv) records the linkage between validation rows and official tasks.

AgentRewardBench's dataset terms require lawful use, respect for third-party rights and any applicable third-party terms, and research use that qualifies as fair use in the applicable jurisdiction. The upstream dataset card provides the full terms.
