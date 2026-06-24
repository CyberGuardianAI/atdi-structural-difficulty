# 本地全量运行手册

## 1. “全量”的定义

本项目把“全量”分成两类：

**任务结构全量**：抽取 benchmark 当前官方 release 或 package snapshot 中全部可见任务、任务配置、任务定义。这个用于 ATDI、覆盖度、聚类、冗余、难度分布分析。

**逐任务结果全量**：同一批任务上，多个模型的 `task_id,model,success` 矩阵。这个用于 RQ1/RQ2/RQ4。不是所有 benchmark 都公开这个矩阵；没有就不能伪造。

## 2. 建议正式实验数据集

正式论文建议至少使用：

```text
WebArena-Verified: full 812 verified tasks
WorkArena: installed package snapshot of config instances / registered tasks
AgentDojo: user tasks + user-injection security cases from installed source snapshot
SWE-bench Verified: full 500-task verified split
AssistantBench: validation + test = 214 tasks
MiniWoB++: installed package registry tasks
```

## 3. WebArena-Verified

方式 A：使用 official CLI 导出 JSON：

```bash
webarena-verified dataset-get --output external/webarena-verified.json
```

方式 B：使用 HuggingFace：

```bash
python - <<'PY'
from datasets import load_dataset
import json, os
os.makedirs('external', exist_ok=True)
ds = load_dataset('AmineHA/WebArena-Verified', split='full')
json.dump([dict(x) for x in ds], open('external/webarena-verified.json','w'), ensure_ascii=False, indent=2)
print(len(ds))
PY
```

抽取：

```bash
python experiments/01_prepare_full_datasets.py \
  --datasets webarena_verified \
  --out-dir data/full \
  --webarena-json external/webarena-verified.json \
  --extract-webarena-hard
```

## 4. WorkArena

```bash
pip install browsergym-workarena
python experiments/01_prepare_full_datasets.py \
  --datasets workarena \
  --out-dir data/full
```

如果自动定位失败：

```bash
python - <<'PY'
import importlib.util
from pathlib import Path
spec = importlib.util.find_spec('browsergym.workarena')
print(Path(spec.origin).resolve().parent)
PY
```

然后传路径：

```bash
python experiments/01_prepare_full_datasets.py \
  --datasets workarena \
  --out-dir data/full \
  --workarena-path /path/to/browsergym/workarena
```

## 5. AgentDojo

```bash
pip install agentdojo
python experiments/01_prepare_full_datasets.py \
  --datasets agentdojo \
  --out-dir data/full \
  --agentdojo-security-mode cross_product
```

如果自动定位失败：

```bash
git clone https://github.com/ethz-spylab/agentdojo external/agentdojo
python experiments/01_prepare_full_datasets.py \
  --datasets agentdojo \
  --out-dir data/full \
  --agentdojo-path external/agentdojo/src/agentdojo \
  --agentdojo-security-mode cross_product
```

注意：AgentDojo 官方论文报告 97 user tasks 和 629 security test cases。代码会抽取当前安装源码 snapshot 中的 user tasks 与 injection tasks，并构造 user-injection security cases。最终是否等于 629 取决于 package version 与源码组织；必须用 `02_audit_full_coverage.py` 审计。

## 6. SWE-bench Verified

```bash
pip install datasets swebench
python experiments/01_prepare_full_datasets.py \
  --datasets swebench_verified \
  --out-dir data/full \
  --swebench-dataset SWE-bench/SWE-bench_Verified \
  --swebench-split test
```

预期任务数：500。

## 7. AssistantBench

```bash
python experiments/01_prepare_full_datasets.py \
  --datasets assistantbench \
  --out-dir data/full \
  --assistantbench-dataset AssistantBench/AssistantBench \
  --assistantbench-splits validation,test
```

预期任务数：214。

## 8. MiniWoB++

```bash
pip install browsergym-miniwob miniwob gymnasium
python experiments/01_prepare_full_datasets.py \
  --datasets miniwob \
  --out-dir data/full
```

该数量是当前安装版本 registry 中全部 MiniWoB task env。

## 9. 覆盖度审计必须运行

```bash
python experiments/02_audit_full_coverage.py \
  --data-dir data/full \
  --datasets webarena_verified,workarena,agentdojo,swebench_verified,assistantbench,miniwob \
  --out-dir results/full_audit
```

论文写作时必须引用 `coverage_audit.csv`，不要口头声称“全量”。
