# CoREx/CERI 三基准研究目标

在 Who&When、τ²-Bench、TRAIL 上分别验证同一套解释图、局部责任裁决和跨任务自我改进（RSI）。按每个基准的原始协议与合作者和可比 SOTA 比较。每次只移除一个组件，追踪从证据、行动到指标的变化，在独立任务上复核收益后决定保留哪些组件。

| 基准 | 截至 2026-11-19 的证据 | 下一项实验 |
| --- | --- | --- |
| Who&When | 184 条公开开发轨迹，历史 512 次模型回复离线重跑为 83/184。相同模型、输入、算法及预算上限下，510 次全新模型回复得到 76/184。新回复上的终局驳回溯源消融为 76 对 76。 | 追踪复核为何把 4 道初判正确题改错。冻结改动后在新回复上对照。队友报告的 70/184 待逐题对齐。 |
| τ²-Bench | Airline 首轮真实交互中，原生、证据拦截、通用提示均为 30/50，拦截触发 0 次。合作者 Retail 冻结开发实跑原生 39/40、修补后 40/40。其 95/95 归档属于 Telecom。 | Airline 检验结束前核对用户授权与工具回执，加等预算通用复核对照。Retail 按 40 题冻结协议复核，Telecom 补齐现有学习消融。 |
| TRAIL | GAIA 117 条的冻结同输入对照为 22.3900% 对 22.1763%，分差来自 1 条。新做的 16 条与另 24 条开发试验，预先指定的局部竞争分别持平于 25.00% 和 30.39%。在 24 条的同一批回复上修正引文定位，联合分升至 32.38%，增加 2 个命中、16 个误报。 | 在其他轨迹上同时核对引文定位带来的命中和误报，检验能否保住配对精确率。 |

Who&When 的正式口径用官方文本解析器，在同题上同时核对责任人和步骤。归档及新实跑的完整回执、两种评分和逐题变动均可离线核验。[184 题独立复现实验](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_reproduction/EXPERIMENT.md)

Airline 的 800 段固定对话曾从 431 增至 441 次成功。同一拦截移入新生成的 50 个任务后未触发。合作者 Retail 的 40 题已在开发时检查过。[Airline 逐题研究报告](https://github.com/Neotheonevd/corex-rsi/tree/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50) · [Retail 40 题协议](https://github.com/Neotheonevd/corex-rsi/tree/bdffd3ccfeabd8c48f3844e0476269a8298c4bb4/v28_upgrade/experiments/retail_40of40_20261118) · [Telecom 冻结提交](https://github.com/Neotheonevd/corex-rsi/commit/3166604ac0eaee0b6456e4a378c4aa02a7987c62)

TRAIL 的论文历史报告为 22.33%，仍需对齐原始样本和回复。新进行的 16 条与 24 条试验共取得 119 个真实模型回复。[局部竞争与证据定位报告](https://github.com/Neotheonevd/corex-rsi/blob/108c557f5b0ef0b4bf1fa6093d2fd7e88cb63950/research_updates/20261118_trail_local_contest/RESULTS_zh.md)

三项均保留各自的评测口径与待完成实验。目前还缺少三项均超过可比 SOTA 的实证。[此前的三项证据记录](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_three_benchmarks/reports/NEXT_RESEARCH_TASK_ACTIVE_THREE_BENCHMARKS_20261118.json)
