# ATDI · LLM 智能体基准的难度归因

**论文** · Intrinsic or Emergent? Measuring the Explanatory Limits of Static Task Structure in LLM-Agent Benchmarks  
**发布** · AAAI 2027 Camera-Ready 公开复现代码与数据

难度归因问题关注仅凭规范化任务说明，在执行前能够恢复多少任务级失败变异。ATDI 将任务映射为 23 个静态结构字段，并在给定学习器族和智能体队列下，用嵌套交叉验证估计可恢复性。研究涵盖七个基准的 13,879 个规范化任务和 102,109 个已观测任务–运行结果，包括仅用于验证的 VisualWebArena。重复运行噪声上限用于判断尚未解释的可靠变异。

[论文正文 PDF](assets/paper.pdf) · [技术附录 PDF](assets/technical_supplement.pdf) · [英文主页](README.md) · [论文架构图 PDF](assets/architecture.pdf) · [公开仓库](https://github.com/CyberGuardianAI/atdi-structural-difficulty)

<p align="center"><img src="assets/architecture.png" alt="ATDI 难度归因架构" width="920"></p>

## 核心结果

| 基准 | 组留出结构 R² | 噪声上限 |
|---|---:|---:|
| SWE-bench Verified | −0.041 | 0.989 |
| AgentDojo | 0.461 | 0.935 |
| Terminal-Bench 2.0 | −0.035 | 0.973 |

AgentDojo 去除注入载荷后，组留出结构 R² 为 0.047。以正则化 Rasch 难度为目标时，组留出结构 R² 从 0.461 降至 0.332。四个 Web 切片用于稀疏验证，VisualWebArena 的 200 条配置对应 100 个官方任务和 74 个模板。

复现脚本输出任务输入字段溯源、嵌套交叉验证预测和区间估计。冻结 E5 编码器对照给出五个基准的语义参考结果。

- [核心源码](src/atdi/) · [CPU 复跑与图表脚本](experiments/)
- [基准任务和公开运行结果](data/full/) · [canonical 数据](data/canonical_v3/)
- [主表与区间](results/dtdi_reviewer_20261201/headline_bootstrap_intervals.csv)
- [安装和复现命令](README.md#reproduction) · [数据来源与许可证](LICENSES.md)
