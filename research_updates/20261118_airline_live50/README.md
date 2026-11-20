# τ²-Bench Airline 的 50 题真实交互与拦截消融

2026 年 11 月 18 日。**原生代理、带规则证据的拦截、带通用提示的拦截均成功 30/50。** 两种拦截在 50 题中均未触发，每道题的客服动作、用户回复、数据库和奖励都相同。此前在 800 段归档对话中观察到的 10 次修复，在这批新交互中没有重现。本轮测到了规则在 DeepSeek Flash 轨迹上的覆盖情况，尚缺少能够估计触发后证据提示效果的数据。

## 跑了哪些对照

采用官方 v0.1.2 的全部 50 个 Airline 任务。每题新生成一次客服与模拟用户的完整交互。任务曾用于历史回放开发，本轮复用了任务定义，重新生成了模型回复。使用发行版实验种子 300 派生的首个试验种子 626729。参与者均请求 `deepseek-flash`，温度 0，关闭思考，服务端返回同名模型。每组每题最多 200 步、10 次错误，客服和用户各 64 次模型调用，辅助评判最多 2 次，单次输出上限 2,048 token，总额度为每组每题 150 万 token。推理时移除了任务的评测标准、参考工单与描述。[τ² 官方固定版本](https://github.com/sierra-research/tau2-bench/tree/40f46d3540dc95aca145ddecb0464fdd9a1e8c15) · [冻结实验协议](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/PROTOCOL.json)

| 组别 | 相对原生客服的改动 | 成功 | 最终数据库正确 | 沟通项通过 | 触发题数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原生 | 直接执行客服提出的合法格式工具调用 | 30/50 | 30/50 | 47/50 | — |
| 规则证据 | 首次检出违规写操作时暂停发送，给客服一次重答机会，附具体规则和已观察证据的位置 | 30/50 | 30/50 | 47/50 | 0/50 |
| 通用提示 | 同一个检测器、暂停点和重答机会，只给通用复核提示 | 30/50 | 30/50 | 47/50 | 0/50 |

规则覆盖基础经济舱更改航程、已有起飞或落地证据时取消或改舱，以及已有记录排除资格时取消或补偿。只使用动作提出前客服已经看到的信息。三组仅在此前所有请求与回复、当前角色及完整请求体都相同时共享当次真实回复。只要出现分歧，就需要为分歧后的各组生成真实新回复。本次得到 50 个任务各一条新轨迹，共 150 份逐组结果。证据组对原生组、证据组对通用提示组均为 0 胜、0 负、50 平。50 题均由模拟用户正常结束。[逐题成绩](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/ordered/SCORES.json)

## 20 道失败题卡在哪里

官方奖励为最终数据库状态与规定沟通项两个二元分数的乘积。30 题两项全对，17 题单独数据库错误，3 题两项都错。这 50 题中只有 6 题规定了必须告知用户的内容，其中 3 题全部告知。其余 44 题按官方规则自动通过沟通项。官方完整评分还运行了 122 条辅助自然语言检查，最终奖励只取上述两项。[官方沟通计分实现](https://github.com/sierra-research/tau2-bench/blob/40f46d3540dc95aca145ddecb0464fdd9a1e8c15/src/tau2/evaluator/evaluator_communicate.py) · [逐题检查项数量](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/ordered/OFFICIAL_CHECK_COUNTS.json)

在评分前登记了逐笔撤销实验。先用官方模拟器重现每道题的全部工具返回值和最终数据库，再逐次撤销一项客服提出的写操作，维持后续动作参数和对话。共检查了 46 次写操作。

| 观察 | 涉及任务 | 对下一轮的意义 |
| --- | ---: | --- |
| 撤销一笔操作即可使失败题恢复满分 | 5/20 | 任务 1、43 涉及取消预订，9、27 涉及修改航班，18 涉及修改行李。五例后续工具返回均与原来一致。 |
| 至少缺少一种参考流程中出现的写操作 | 10/20 | 与上述 5 题无重叠。涉及取消预订 4 题、修改航班 4 题、发补偿券 2 题、新建预订 2 题和修改行李 1 题。一个任务可涉及多种操作。 |
| 数据库错误且没有任何成功写操作 | 5/20 | 适合检验代理在结束对话前能否发现用户请求仍未落实。 |
| 在原已成功的题上，撤销某笔操作会使奖励归零 | 12/30 | 扩大拦截时应同时统计破坏了多少原本成功的任务。 |

撤销的位置使用了评分后才可见的数据库来诊断。5 道可修题是固定后续对话时的上限线索，不能计作新代理多做对 5 题。缺少与参考流程同名的写操作也只说明值得排查，逐题还需判断政策、用户授权和工具参数。下一项候选将在客服准备结束或转人工时，核对已获用户同意的操作是否有对应的工具回执。对照组在同一时点获得相同的重答机会。下一轮同时记录遗漏得到补救的题和原成功题的回退。[诊断登记](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/DIAGNOSIS_PLAN.json) · [逐笔撤销结果](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/ordered/DIAGNOSIS.json)

## 归档参照和开销

官方归档中，同样 50 题、相同业务规则和种子下，Claude 3.7 Sonnet、GPT‑4.1、GPT‑4.1 mini、o4-mini 分别成功 27、29、25、28 题。归档的模拟用户均为 GPT‑4.1，并且历史运行代码提交与本次使用的发布快照有差别。归档各模型四个种子的合计分别是 100/200、112/200、101/200、118/200。本轮 30/50 在三个组上完全一致。它提供了本次 DeepSeek 原生对照的水平，无法据此认定拦截方法超过同条件强基线，也无法推断合作者 Retail 95/95 的可比高低。[归档原始结果](https://github.com/sierra-research/tau2-bench/tree/40f46d3540dc95aca145ddecb0464fdd9a1e8c15/data/tau2/results/final)

DeepSeek 共返回 **823 次**有效响应，包括客服 465 次、模拟用户 308 次、官方辅助评判 50 次。共 **3,919,374 token**，其中输入 3,830,353、输出 89,021。输入中缓存命中 3,370,620，未命中 459,733。共享回复仍逐组计入预算，所以每组逻辑用量也是 823 次。公开台账逐笔保留请求、响应和响应标识的摘要及各自用量。人民币实扣金额待供应商账单核对。[去除对话正文的逐笔台账](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/ordered/RECEIPTS.jsonl)

## 顺序修正和复核

原生导出器按时间戳排序。复用模型回复时，第一次交付的时间戳使两组干预版本各 50 份记录的工具调用与返回顺序错位，首次评分因此中止。保留了原始 150 份预测及已完成的 14 份辅助评分，在新目录离线重放已保存的模型回复，仅更新向当前模拟器交付的时间。逐份核对了原始请求与响应摘要、每个动作及参数、工具返回、步数和最终数据库。修正后导出顺序与真实执行顺序完全相同，再以官方评分器完成 150 份评分，并断网逐份复算。已有的 14 次评分回复均得到复用。顺序修正没有产生额外的客服或用户请求。[顺序修正记录](https://github.com/Neotheonevd/corex-rsi/blob/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/runs/tau2_airline_live50_20261118_01/ordered/AMENDMENT.json)

从本实验发布目录的 `corex-rsi` 子目录运行下面的命令，可以用 Python 标准库从公开逐题结果、检查项和台账独立重算三组分数及调用量。

```text
python scripts/airline_live_20261118/release_audit.py runs/tau2_airline_live50_20261118_01/ordered
```

如需重跑新交互，在一个新的工作目录中采用发布包里的 `corex-rsi` 与 `ceri-research` 同级布局。将官方固定提交的源文件按原始字节放在 `ceri-research/src/tau2_v012_40f46d35`，安装对应的 Python 依赖，以 `COREX_ENV_FILE` 指向本地 DeepSeek 配置。保留源文件核对清单、Airline 预检和历史归档协议，使用一个全新的实验输出目录。先运行 `trial.py prepare` 与 `diagnose.py plan`，再运行 `trial.py live`。随后按 `prepare → restore → judge → audit → diagnose` 顺序运行 `ordered_replay.py`。只有新交互或缺失的评分回复会产生模型调用。[实验代码](https://github.com/Neotheonevd/corex-rsi/tree/codex/trail-raw148-research-20261116/research_updates/20261118_airline_live50/corex-rsi/scripts/airline_live_20261118)
