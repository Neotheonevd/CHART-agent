# CoREx/CERI 三基准研究目标

在 Who&When、τ²-Bench、TRAIL 上分别验证同一套解释图、局部责任裁决和跨任务自我改进（RSI）。按每个基准的原始协议与合作者和可比 SOTA 比较。每次只移除一个组件，追踪从证据、行动到指标的变化，在独立任务上复核收益后决定保留哪些组件。

| 基准 | 截至 2026-11-18 的证据 | 下一项实验 |
| --- | --- | --- |
| Who&When | 184 条公开开发轨迹上，同预算联合正确 83 条。合作者报告 79 条，历史逐例响应仍待对齐。 | 检验有原文依据的备选责任人和步骤，在相同调用与 token 预算下能否纠正初判并保住原有正确案例。 |
| τ²-Bench | Airline 首轮真实交互中，原生、证据拦截、通用提示均为 30/50，拦截触发 0 次。逐笔撤销发现 5 道失败题能靠撤销一项写操作恢复，另有 10 道失败题缺少至少一类参考写操作。Telecom 已有 97 对完整的学习开关对照。 | Airline 检验结束对话前核对用户授权与工具回执，加等预算通用复核对照。Retail 对齐合作者 95/95 的任务和口径。Telecom 补齐剩余 17 条学习对照。 |
| TRAIL | GAIA 117 条上，关系字段修正版联合分 22.3900%，同输入合作源码复现 22.1763%。分差来自 1 条。在这批轨迹中已找到 55 条有成对原文证据和不同责任解释，既定 16 条试点中有 6 条满足条件。 | 在相同的最后一次模型调用里比较两个责任位置或错误类别。分别去掉双端原文和局部竞争，核对新增命中、原有命中损失和误报。 |

TRAIL 的修正版相对冻结对照新增 8 个“位置＋类别”配对，其中 1 个命中、7 个未命中。它也移除了 8 个原先未命中的配对。逐一拿掉每条轨迹重算，移除唯一改善的那条后两版联合分相同。这次核验复用已封存预测，新增模型调用为零。论文历史报告的 22.33% 仍需独立对齐原始样本和响应。

Airline 的 800 段归档固定对话曾从 431 增至 441 次成功。同一拦截移入新生成的 50 个任务后未触发，尚无同模型交互收益。TRAIL 新登记的 55 条说明可以进行哪些局部对照，其评分有待正式消融。[Airline 逐题研究报告](https://github.com/Neotheonevd/corex-rsi/tree/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50) · [TRAIL 候选登记](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_trail_local_contest/runs/trail_local_contest117_20261118_01/MANIFEST.json)

三项均保留各自的评测口径与待完成实验。目前还缺少三项均超过可比 SOTA 的实证。[此前的三项证据记录](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_three_benchmarks/reports/NEXT_RESEARCH_TASK_ACTIVE_THREE_BENCHMARKS_20261118.json)
