# Retail 收货城市冲突的定向核实与原生状态回放

同一批 77 个官方任务各跑了两段对话。把顾客口述的城市和同一顾客的档案、订单回执交给客服复核后，只有一段历史对话改变了操作。四种方法在新对话的验证集均为 **27/37**，测试集均为 **35/40**，逐题成功与失败也完全相同。筛除预先登记的设计题 111 后，四种方法在新测试对话中均为 **34/39**。保留合作者的原版流程。[评分前登记](https://github.com/Neotheonevd/corex-rsi/commit/e2495ee624533d578d47bf655715efe20f43e88f) · [616 份原生结果封存](https://github.com/Neotheonevd/corex-rsi/commit/5dd4b5c22af8ded70e55915ff34608b1a9e103c7)

| 原生完整奖励 | 已有验证对话 | 已有测试对话 | 新验证对话 | 新测试对话 |
| --- | ---: | ---: | ---: | ---: |
| 合作者冻结版 | 31/37 | 33/40 | 27/37 | 35/40 |
| 相同时机做通用复核 | 31/37 | 33/40 | 27/37 | 35/40 |
| 复核时指出顾客口述的城市 | 31/37 | 33/40 | 27/37 | 35/40 |
| 同时提供顾客原话和相冲突的档案、订单回执 | 31/37 | 33/40 | 27/37 | 35/40 |

各组使用同一版本的 DeepSeek Flash、原生客服与用户工具、官方裁判和逐角色预算。三个有复核的组共享触发条件与复核机会。历史对话仅在请求及其完整前缀一致时共用回复，分岔后重新请求。新对话从空缓存开始，各方法在同一题上的相同请求只采样一次，以便追踪方法本身引起的差异。每一列包括全部预定任务。两批对话共用 77 个任务编号，其中测试题曾用于开发。合作者另有一次 40/40 的历史归档。[官方划分](https://github.com/sierra-research/tau2-bench/blob/937fe68bbcc41b81dd1471dea385224ae0662148/data/tau2/domains/retail/split_tasks.json) · [合作者归档与固定实现](https://github.com/Neotheonevd/corex-rsi/tree/bdffd3ccfeabd8c48f3844e0476269a8298c4bb4/v28_upgrade/experiments/retail_40of40_20261118) · [逐题同奖核对](CASES.json)

## 为什么改了动作，分数仍然相同

第 111 题的已有对话在第 16 条消息给出了城市，第 7、14 条分别返回了顾客档案和待处理订单的地址。三个复核组都在第 26 条消息、商品变更提交之前获得了一次复核机会。通用组维持先改商品。只提供顾客原话时，客服先成功修改了目标订单收货地址。两种来源都提供时，客服多问一次，随后先改商品。四组均完成了官方期望的三项操作，也均通过对话要求，最终数据库检查均失败。新对话里的同一题四组均通过；另外 76 段新对话也没有触发复核。[证据位置、工具回执与逐题奖励](CASES.json)

逐条撤销实际写入，定位到了失分的具体原因。已有对话里顾客提到两件商品的收货安排，四组都修改了第二张订单的地址。官方期望的地址变更只涉及第一张订单。在原生数据库中保留其余每个动作，只撤销第二张订单的地址写入，四组的数据库就都与目标完全一致。分别撤销其余任一写入时，数据库仍不一致。反向检验中，把同样的额外写入加到已成功的新对话末尾，数据库就从一致变成不一致。用公开任务动作又独立复现了 5 段轨迹的 25 个原生数据库状态。这个结果解释了给定后续动作时数据库评分为何变化。它只覆盖一道已知题，也没有测量重新生成后续对话的完整奖励。顾客表述与评分目标之间的差异值得单独记录。[逐动作原生状态分叉](NATIVE_FORKS.json) · [公开任务复算程序](scripts/reproduce_forks.py)

本轮共有 1,291 份新模型回执，输入 6,114,259、输出 127,326，合计 **6,241,585 token**，没有状态未明的请求。另复用 1,240 份历史回执，当时计量为 5,847,266 token。未取得人民币实付账单。四组共 616 次原生交互均已从保存的回执离线重演，核对了消息、工具动作、逐角色调用、评分和结果。共享包提供题号、源码、调用哈希及独立复算所需的记录。[分组成绩](RESULTS.json) · [回执计量](RECEIPTS.json)

## 复算

前两条命令核对发布记录，并在官方环境重建第 111 题的 25 个数据库状态。从分支下载本目录和相邻的 20261119_retail_scoped_planning、20261120_retail_pending_address。INPUTS 按前一版说明准备，包含 official_peer、peer 和两份原生依赖目录。[上游输入与准备说明](../20261119_retail_scoped_planning/RESULTS_zh.md)

~~~text
python -I -S -B scripts/reproduce_city.py check
python -I -B scripts/reproduce_forks.py --parent ../20261119_retail_scoped_planning --inputs INPUTS
~~~

若要独立生成 37+40 段新对话，用自己的本地凭据和独立的输出目录。相同方法重新采样可以得到不同分数。下列步骤在新运行自己的回执上完成复演与计分。

~~~text
python -I -B scripts/reproduce_city.py init --parent ../20261119_retail_scoped_planning --address ../20261120_retail_pending_address --inputs INPUTS --work MY_RUN
python -I -B scripts/reproduce_city.py live --parent ../20261119_retail_scoped_planning --address ../20261120_retail_pending_address --inputs INPUTS --work MY_RUN --settings SETTINGS
python -I -B scripts/reproduce_city.py replay --parent ../20261119_retail_scoped_planning --address ../20261120_retail_pending_address --inputs INPUTS --work MY_RUN
python -I -B scripts/reproduce_city.py score --parent ../20261119_retail_scoped_planning --address ../20261120_retail_pending_address --inputs INPUTS --work MY_RUN
~~~
