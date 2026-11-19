# CoREx/CERI 三基准研究目标

在 Who&When、τ²-Bench、TRAIL 上分别验证同一套解释图、局部责任裁决和跨任务自我改进（RSI）。按每个基准的原始协议与合作者和可比 SOTA 比较。每次只移除一个组件，追踪从证据、行动到指标的变化，在独立任务上复核收益后决定保留哪些组件。

| 基准 | 截至 2026-11-19 的证据 | 下一项实验 |
| --- | --- | --- |
| Who&When | 提供原任务参考答案时，历史归档 83/184、独立原系统 76/184，两次下游裁决对照 67→68、77→79。隐藏答案时，原版首判对公开 ATAP 平均高 9.51 个百分点，实际输入长 2.77 倍。双方读取相同材料后，短版差 0.54、全文差 2.17 个百分点，两个区间均包含零。 | 保留完整原文作为首判对照。检验哪些查证可以可靠区分已经入围的候选，并用原生修复回放验证查证顺序。 |
| τ²-Bench | Airline 两个 50 题队列的五组分别同为 29/50、30/50。Retail 跨题经验候选与冻结合作者对比，留出题 32 对 33/37，官方测试两次分别 39 对 39/40、39 对 38/40。去掉经验后成功数逐题相同。Telecom 两种顺序的开启与冻结组均为 114/114，开启后分别少用 44、59 次调用。另 20 题上原生客服 19/20，空经验和迁移组均为 20/20，其中一题的 APN 经验节省 9 次调用。 | Retail 检验在一次性写操作前能否识别顾客已提出的同单需求，同时记录政策符合性及多余追问。Airline 研究复合预订与取消资格。Telecom 在有 APN 故障和其它初始条件的独立对话中复核调用节省。 |
| TRAIL | 两次从头实跑，冻结查证策略加局部裁决在 117 条上的联合分为 23.2778%、22.8913%，同轮合作者为 22.3958%、21.6549%。配对平均高 1.0592 个百分点，95% 区间 +0.2733 至 +2.0368。学习与手写查证各赢一轮。两条预选轨迹上的同模型 Sauron 已完成，报告配对更少、精确率更高。 | 在锁定的候选和查证输入上，检验要求引文证明错误值确实被采用后，能否减少误报并保留联合命中。 |

Sauron 作者流程在两条预选轨迹上分别用了 59、147 次调用，联合分平均 41.67%，配对精确率 58.33%。CERI 每题七次调用，两轮联合分 50.00%、66.67%，精确率 10.00%、20.00%。该比较展示同一模型在两条轨迹上的覆盖、误报和查证开销，全量外部排名仍待确认。[两题逐项判定、两档预算和官方评分复核](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_sauron_gaia_adapter/RESULTS_zh.md)

新实验将不同查证方法的实际调用机会、查阅次数和原文字符数逐题配平。图裁决在相同回复上新增 42 个位置与类别配对，2 个获标注支持。相对合作者的整体提高与某个局部编辑规则的单独收益需分别核算。[两轮等预算查证、消融和复现入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_reader_choice/RESULTS_zh.md)

Who&When 的正式口径用官方文本解析器，在同题上同时核对责任人和步骤。归档及新实跑的完整回执、两种评分和逐题变动均可离线核验。[184 题独立复现实验](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_reproduction/EXPERIMENT.md)

ATAP 作者版单次读取的四个组共有 736 个新回复。CoREx 首判两轮平均领先 9.51 个百分点，按题族配对重采样的 95% 区间为 3.19 至 15.93 个百分点。对照使用相同的调用机会和输出上限，包含提示、原文展示及解析差异。用 ATAP 原生评分器复算，联合正确数分别为 71 对 56、72 对 54。[预登记、逐题预测和复现入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_external_reader/RESULTS_zh.md)

双长度对照的 1,474 个独立回复已核验。解除每事件 400 字符截断后，ATAP 两轮各多对 16 题，CoREx 多对 20、18 题。固定原文后，CoREx 未达到预登记的双长度领先标准。[八组实跑、实际原文及逐题得失](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_matched_views/RESULTS_zh.md)

本次十组同预算研究核验了 2,504 个新回复。三轮在实际复核时已有 127/137、125/137、134/141 题看见了正确步骤的部分正文。补充片段后，只有第二候选正确的 24、26、25 题中分别选对 5、5、6 题。关联检索未达到预登记的升级门槛。[原文覆盖、逐题判决与完整消融](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_candidate_coverage/RESULTS_zh.md)

隐藏答案的 Who&When 实验核实了 5,977 个有效回复和 1 笔未知请求。11 组跑完全程，另 1 组保全了 184 个首判。相同回复上的竞争改判救回 6 个题次、丢掉 19 个。补齐发言者身份使更多证据能够绑定，四轮首判联合分的变化为 0、−1、0、0。算法生成子集的原系统步骤分为 50.53%，人工设计子集为 22.99%。公开 EMFA 的 DeepSeek 行分别为 40.48% 与 24.56%，模型版本和预算仍有差异。[完整研究与复核入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_seed_contest/RESULTS_zh.md) · [EMFA 表 2](https://arxiv.org/html/2610.11600v1)

这批回复也核验了七种下游裁决。保留单一首判的三轮里，下游溯源使联合正确数从 73、76、72 变为 75、76、73。11 个完整流程中，移除“沿用同一主张”丢掉 9 个题次，集中在两题。排除四个旧设计案例后，整个下游溯源救回 2 个题次、丢掉 1 个。[下游七项同回复比较](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_seed_contest/downstream/RESULTS_zh.md)

最新两轮的真实回复逐笔通过核验，七个推理版本均从空白检查点重建。TRAIL 的完整返回状态在模型输入中的覆盖不足，36 组同参数动作中有 33 组缺少完整证据。[Who&When 双重复与逐项消融](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_who_review_stability/RESULTS_zh.md) · [TRAIL 117 条返回状态审计](https://github.com/Neotheonevd/corex-rsi/blob/c32963aed688a6a34ef373b4a732aa7c63eedd32/research_updates/20261119_trail_repeated_result/RESULTS_zh.md)

Airline 的 800 段固定对话曾从 431 增至 441 次成功。同一拦截移入新生成的 50 个任务后未触发。合作者 Retail 的 40 题已在开发时检查过。[Airline 逐题研究报告](https://github.com/Neotheonevd/corex-rsi/tree/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50) · [Retail 40 题协议](https://github.com/Neotheonevd/corex-rsi/tree/bdffd3ccfeabd8c48f3844e0476269a8298c4bb4/v28_upgrade/experiments/retail_40of40_20261118) · [Telecom 冻结提交](https://github.com/Neotheonevd/corex-rsi/commit/3166604ac0eaee0b6456e4a378c4aa02a7987c62)

Airline 新实验共取得 970 个新回复，500 份交互和官方得分已断网重建。全新组有一题发生了缺少政策依据的取消操作，两种行为同得零分。[Airline 五组实跑与机制追踪](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_airline_obligations/RESULTS_zh.md) · [Retail 的匹配官方版本](https://github.com/sierra-research/tau2-bench/tree/937fe68bbcc41b81dd1471dea385224ae0662148)

Retail 两个独立队列的 40 个首轮请求全部一致，27 道题的首条模拟用户回复已经不同。独立两组的净差 6 题中，7 题改善、1 题退步。修复组实际触发 4 题，和改善题重叠的只有第 27 题。[Retail 独立双组复现与逐题诊断](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_retail_protocol_audit/fresh/INDEPENDENT_RESULTS_zh.md)

Retail 四项消融均使用 40 题的相同前缀。完整组在第 27 题成功换货，关闭写操作前置条件检查后，先被接受的退货阻断了换货。第 38 题的三条记录中，客服都依照用户明确选择取消订单，官方目标原因与该选择冲突。[Retail 四项消融、回执与评分](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_retail_protocol_audit/fresh/components/RESULTS_zh.md)

Telecom 的 228 条轨迹与 11,622 次状态转换已逐步重放。经验在 23 题改变了实际工具操作序列，显式引证覆盖 41 个来源任务。合作者的 95/95 是在 114 个已尝试任务中按已判分任务计算的成绩。两个公开版本含相同的 114 个任务定义，载入顺序仅有 17 个位置一致。[Telecom 学习消融、逐题证据与调用账本](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_telecom_chronological/RESULTS_zh.md)

Retail 新研究用 37 道官方训练题取得 12 种有重复来源的经验，另 37 题留出评测，40 道测试题独立生成两轮。七组对照只在两题改变完整组与队友间的胜负，方向相反。3,083 个新回复和 856 次原生交互已复核，同题外部参考也从 456 份公开轨迹重新计算。[Retail 七组研究、外部参考与复现入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_retail_scoped_planning/RESULTS_zh.md)

Telecom 的顺序复验新增 774 个 DeepSeek 回复。冻结组在 114 题全部重现原对照路径，开启学习组有 24 题走入新的模型交互。开启学习后少用 643,978 个 token，较冻结组减少 2.65%，成功数相同。两种顺序使用相同的公开任务及冻结对照。[官方载入顺序复验与 20 题输入核对](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_telecom_chronological/order/RESULTS_zh.md)

Telecom 的 20 题迁移试验使用与 114 题不同的任务和初始状态。新实跑共取得 738 个模型回复，七组共 140 条完整交互通过独立原生复演。第 8 题从原生客服失败变为 CERI 空经验成功。第 17 题保留 APN 经验时用 25 次模型调用，空经验或仅关闭 APN 经验时均用 34 次，三个版本都成功。关闭其它三项经验后，全部 20 题重现完整组的对话。[迁移、四项消融与可复现运行包](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_telecom_small20/RESULTS_zh.md)

TRAIL 的论文历史报告为 22.33%。本轮两组均沿用各自冻结的前六次调用并重新运行最后一次裁决，五个版本两轮共收到 1,170 份新回复。按轨迹配对，完整候选比同轮合作者的平均联合分高 0.4151 个百分点，95% 区间为 0 至 1.0745。77 条预定子集的优势集中在一题。[两轮实跑、逐题增减和两项独立消融](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_claim_checks/RESULTS_zh.md) · [早期局部竞争试验](https://github.com/Neotheonevd/corex-rsi/blob/108c557f5b0ef0b4bf1fa6093d2fd7e88cb63950/research_updates/20261118_trail_local_contest/RESULTS_zh.md)

后续从原始轨迹开始的七组双重复新增了 2,756 个有效回复。合作者的两轮局部比较中，0/2,485 次按编号绑定候选关系；显式提供返回字段后为 1,357/2,348。单独接通关系编号对联合分一升一降。跨题经验在两轮合计 146 个题次改变读取顺序或范围，其中 11 个更换了实际读段，8 个改变最终请求。两轮的真阳性配对逐题相同，暂时保留冻结组。新裁决器在全量上的平均精确率比同轮合作者高 0.4578 个百分点，95% 区间为 0.1557 至 0.8173。预登记升级标准未达到。[新实跑、独立评分和逐题复现包](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_fresh_prefix/RESULTS_zh.md)

TRAIL 的四组实跑固定前六次调用，每组重新生成第七次裁决。完整组相对移除终局对照的版本为 14 胜、3 负、100 平。完整组相对草稿新增 6 个命中、75 个误报，同时删掉 9 个命中、87 个误报。逐项独立判断取得 21.8568% 联合分。独立脚本从官方轨迹核验了 775 条已执行编辑的原文位置。[四组消融、逐题坐标与断网评分](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_outcome/RESULTS_zh.md)

TRAIL 的编号裁决双重复共取得 1,638 份新回执。完整组在 A、B 两轮各误删 23、20 个正确配对，去掉单列终局后降为 7、3 个。使用 Sauron 附录的位置映射后，两轮合作者联合分均高于该消融候选。队友可以从公开 TRAIL 轨迹重建全部 351 个编号请求，断网复算结果，也可以独立调用最后一轮。[两轮实跑、复现命令与逐项消融](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_indexed/RESULTS_zh.md)

TRAIL 的 C、D 两轮获得 934 份新回执。撤销旧归因时要求替代节点保留同一类别，保住了 1 个正确配对，也在两个重复中分别留下 29、26 个误报。必须获得早期专家同位置同类别提名或直接执行错误才允许新增，减少了 87、83 个误报，同时损失了 5、3 个命中。联合阻塞动作在两轮均无有效触发。两种预先登记的候选均未满足全量和 77 条子集同时超过两种基线的条件。[原始引文、责任转移、两轮对照与复现入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_source_transfer/RESULTS_zh.md)

三项均保留各自的评测口径与待完成实验。目前还缺少三项均超过可比 SOTA 的实证。[此前的三项证据记录](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_three_benchmarks/reports/NEXT_RESEARCH_TASK_ACTIVE_THREE_BENCHMARKS_20261118.json)

Telecom 新完成的单次查证实验让规则从 70 个单故障原生回执学习。给定两个候选病因时，在 252 个单故障场景中首次选对 252 个，固定查状态栏选对 216 个，官方手册的两种检查顺序同为 252 个。126 个双故障场景均需再修另一项才恢复彩信；无条件修两项则在 78 个已恢复场景破坏了结果。这里有 6 个完整测试起点，2 个未见于训练。开放对话的候选发现、完整任务奖励与跨基准迁移仍待验证。[实验前冻结的规则、逐步原生回执和复现入口](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_tau2_evidence_choice/RESULTS_zh.md)

### 11 月 18 日的三项数字如何比较

当日 Who&When 的 83/184 和 TRAIL-GAIA 的 22.39% 是开发过程中得到的成绩，队友论文分别报告 79/184 和 22.33%。Who&When 的 83 可以从原回复重算，独立重新请求得到 76。TRAIL 当时的同输入、同评分对照中，格式修正版为 22.3900%，队友源码为 22.1763%，只有一条轨迹改善；后来四轮同条件比较，这个格式修正版一轮领先、一轮持平、两轮落后。τ² Airline 的 431→441/800 比较的是同一批归档对话上启用规则前后，独立生成对话时原生客服和规则组同为 30/50。上述三个差值不能合计为对队友的三项胜绩，也不能据此断定队友三项全胜。[原表与历史对照](https://github.com/Neotheonevd/corex-rsi/blob/4904fee806839eff111e26f3658901fb19176d61/research_updates/20261116_trail_raw148/reports/CERI_三数据集研究进展_20261118.txt) · [TRAIL 前两轮](https://github.com/Neotheonevd/corex-rsi/blob/ef9999ffe960f4f4a3d93617365d29a5398f3ff9/research_updates/20261119_trail_indexed/RESULTS_zh.md) · [TRAIL 后两轮](https://github.com/Neotheonevd/corex-rsi/blob/07b9e3c87172679d11175eb2dc6329ce3a285832/research_updates/20261119_trail_source_transfer/RESULTS_zh.md)
