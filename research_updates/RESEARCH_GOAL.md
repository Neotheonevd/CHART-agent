# CoREx/CERI 三基准研究目标

在 Who&When、τ²-Bench、TRAIL 上分别验证同一套解释图、局部责任裁决和跨任务自我改进（RSI）。按每个基准的原始协议与合作者和可比 SOTA 比较。每次只移除一个组件，追踪从证据、行动到指标的变化，在独立任务上复核收益后决定保留哪些组件。

| 基准 | 截至 2026-11-20 的证据 | 下一项实验 |
| --- | --- | --- |
| Who&When | 提供原任务参考答案时，历史归档 83/184、独立原系统 76/184，两次下游裁决对照 67→68、77→79。隐藏答案后，本轮两次独立首判 73、74/184，查共同前提后为 71、73。两种首判都错的题中，查共同前提比固定查证多读到 14、7 题的标注步骤原文。两轮都没有采纳新的正确归因。 | 保留首判。在可分叉的原生状态下识别正反两种证据是否能使后续状态和动作发生预期变化，再检验这种反馈能否指导静态日志的查证和裁决。 |
| τ²-Bench | Airline 两个 50 题队列的五组分别同为 29/50、30/50。Retail 两次经验候选与合作者分别为 39 对 39/40、39 对 38/40。同单收货规则改变了四个题次的操作顺序，开关训练经验逐题同奖。随后城市冲突规则的四组在新对话中同为 27/37、35/40，仅在一段已有对话触发。Telecom 两种顺序的开启与冻结组均为 114/114，开启后分别少用 44、59 次调用。另 20 题上原生客服 19/20，空经验和迁移组均为 20/20。 | Retail 用原生状态分别检验收货变更涉及哪张订单、顾客怎样确认以及每一项实际写入的影响。Airline 研究复合预订与取消资格。Telecom 在独立对话中复核流量配置经验的调用节省。 |
| TRAIL | 原始位置上，前两轮学习查证加图裁决为 23.2778%、22.8913%，同轮合作者为 22.3958%、21.6549%。新两轮要求核对实际采用后为 21.5993%、23.5070%，同轮合作者为 21.7653%、23.5222%。同模型 Sauron 在原始位置得 11.0064%，按其 D.3 映射得 14.6225%，前两轮学习查证在同一映射下为 27.6521%、28.7709%。复用两对独立实跑后，要求两次阅读相互支持使精确率平均提高 5.54 个百分点、联合分降低 2.25 个百分点，均相对同样两次阅读的并集。 | 区分两种遗漏。在两轮均未提出的位置检验新证据来源，在至少一次找对的位置检验能否辨别遗漏的错误类别。继续按相同调用上限量化命中、误报和误删。 |

Retail 的四组在 194 段对话上完成了 776 次原生交互复演。同单收货规则只在两个任务中改变了商品修改和地址确认的先后，四个题次均未增加成功数。随后在 154 段对话上检验了顾客口述城市与系统档案的冲突。三种复核只在已有的第 111 题触发。逐项撤销表明，四个已有分支均因向第二张订单写入地址而未通过数据库检查。在新成功对话上补入该操作，也会使数据库不匹配。用公开任务独立重建了 25 个状态。顾客原话涉及两件商品，这个已知案例只支持对执行后果的判断。[同单收货实验](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261120_retail_pending_address/RESULTS_zh.md) · [城市核实与原生分叉](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261120_retail_city_conflict/RESULTS_zh.md)

TRAIL 的两对实跑在 581 个标注配对中各完整找对 146、147 个。两轮任意一次均未提出正确类别、但至少有一轮找对位置的有 193、228 个，另外 242、206 个的位置均未被提出。新规则各少报 409、433 个误报，同时损失 24、14 个命中。原始轨迹和官方评分重新核验了八种聚合规则，未调用新的模型。[同预算比较与逐轨迹遗漏](https://github.com/Neotheonevd/corex-rsi/blob/707c2afef97e97cee88647d9bbde1aced89a455d/research_updates/20261120_trail_two_readings/RESULTS_zh.md)

Who&When 同来源首判研究中，两种方法各独立采样两轮。这四个全文回答在 184 条中有 83 条至少提过一次正确的责任人和步骤。人工设计的 58 条中有 19 条提过正确责任人，四次均未提对步骤。这里测量已存候选的事后覆盖率，不能计成一次上线运行的联合分。[逐题候选覆盖与一致误判](https://github.com/Neotheonevd/corex-rsi/blob/c460c3c069164e5708f783c580c7f532ff71e652/research_updates/20261119_who_matched_views/coverage_audit/RESULTS_zh.md)

TRAIL 的新两轮完整对照平均落后同轮合作者 0.0906 个百分点，按轨迹配对的 95% 区间为 −0.6361 至 +0.4542。来源与实际采用检查在第二轮成功删除一项来自日志复述的误报。模型提出的上游归因和下游改写均未导致责任转移。此次实验证实了局部去重的一个实例，转移和联合责任仍缺少实际触发证据。[冻结前登记、两轮逐条增减与官方评分](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_trail_value_use/RESULTS_zh.md)

Sauron 的全量复验完成 117 条的 2,445/2,457 项判定。一条因请求预留上限提前停止，全量分母保留。完成或达到登记预算后共 12,215 次调用，两条早期试跑中出现的精确率领先在全量中反转。按所有方法对称的 D.3 位置映射，冻结学习查证两轮平均联合分比同模型适配高 13.59 个百分点，95% 配对区间为 +8.70 至 +18.50。外部原论文在不同模型上报告 40% 和 44%。[117 条核对与复现](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261120_sauron_full117/RESULTS_zh.md) · [两条原始试跑](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261119_sauron_gaia_adapter/RESULTS_zh.md) · [原论文表 3](https://arxiv.org/html/2610.17724v1#S5.SS4)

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

本轮 Who&When 的 3,300 个有效模型回复已断网重建。对共同前提的五次改判，三次把正确答案改错。新学到的查证顺序在 136 题的两次评测均比首判少 1 题。原文覆盖增加、两名审查者同意以及最终归因正确可以分别核对。[两轮实跑、逐项消融及原文覆盖](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261120_who_shared_premise/RESULTS_zh.md)

### 11 月 18 日的三项数字如何比较

当日 Who&When 的 83/184 和 TRAIL-GAIA 的 22.39% 是开发过程中得到的成绩，队友论文分别报告 79/184 和 22.33%。Who&When 的 83 可以从原回复重算，独立重新请求得到 76。TRAIL 当时的同输入、同评分对照中，格式修正版为 22.3900%，队友源码为 22.1763%，只有一条轨迹改善；后来四轮同条件比较，这个格式修正版一轮领先、一轮持平、两轮落后。τ² Airline 的 431→441/800 比较的是同一批归档对话上启用规则前后，独立生成对话时原生客服和规则组同为 30/50。上述三个差值不能合计为对队友的三项胜绩，也不能据此断定队友三项全胜。[原表与历史对照](https://github.com/Neotheonevd/corex-rsi/blob/4904fee806839eff111e26f3658901fb19176d61/research_updates/20261116_trail_raw148/reports/CERI_三数据集研究进展_20261118.txt) · [TRAIL 前两轮](https://github.com/Neotheonevd/corex-rsi/blob/ef9999ffe960f4f4a3d93617365d29a5398f3ff9/research_updates/20261119_trail_indexed/RESULTS_zh.md) · [TRAIL 后两轮](https://github.com/Neotheonevd/corex-rsi/blob/07b9e3c87172679d11175eb2dc6329ce3a285832/research_updates/20261119_trail_source_transfer/RESULTS_zh.md)
