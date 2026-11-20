# TRAIL-GAIA 全部 117 条上的同模型 Sauron 对照

在同一个 `deepseek-flash` 模型和 117 条轨迹上，按 Sauron 附录 D.3 对各方法使用相同的位置映射，本次重建的 Sauron 适配器取得 **14.62%** 的位置与类别联合分，合作者的两轮为 **26.53%、27.18%**，先前冻结的学习查证加局部裁决为 **27.65%、28.77%**。三种流程都固定后才开始外部基线实跑。Sauron 原论文在 GPT-5.6 Sol 和 Terra 上分别报 **44%、40%**。本文重建了其公开验证器的 TRAIL 接口，模型与原论文不同，结果支持的是这一组 DeepSeek 实现之间的比较。[实验前登记](https://github.com/Neotheonevd/corex-rsi/commit/b6f85ef4bebc67392666a478a856aed4ae26cd45) · [评分前封存](https://github.com/Neotheonevd/corex-rsi/commit/956ca3fff5312f12217aea38c84ef8c0c67a68de) · [Sauron 论文表 3 与附录 D.3](https://arxiv.org/html/2610.17724v1#S5.SS4)

| 方法 | 原始位置联合分 | 原始位置配对精确率 | D.3 映射联合分 | D.3 映射配对精确率 | 映射后的命中 / 误报 / 漏报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sauron 作者调度，到第七次调用 | 0.00% | 0.00% | 0.00% | 0.00% | 0 / 0 / 581 |
| Sauron 作者调度，运行至完成或登记上限 | 11.01% | 7.19% | 14.62% | 12.26% | 87 / 825 / 494 |
| 合作者，两轮 | 22.40%、21.65% | 17.57%、17.55% | 26.53%、27.18% | 21.81%、22.41% | 150 / 611 / 431；150 / 652 / 431 |
| 学习查证加局部裁决，两轮 | 23.28%、22.89% | 17.81%、18.53% | 27.65%、28.77% | 22.00%、23.53% | 163 / 612 / 418；163 / 633 / 418 |
| 手写查证加同一裁决，两轮 | 23.32%、22.79% | 17.98%、18.63% | 27.60%、28.43% | 22.12%、23.68% | 163 / 605 / 418；162 / 638 / 419 |

联合分是在每条轨迹上计算已命中的标注配对占比，再对轨迹求平均。配对精确率的分母为模型给出的配对数，空预测按零处理。表中误报与漏报为逐例计数之和。原始位置与 D.3 映射各自对所有方法使用同一组规则。外部方法先前在两条试跑轨迹上表现出更高精确率，这个结果在全部 117 条上出现了反转。[逐题预测](PREDICTIONS.json) · [逐题得失](PER_CASE.json) · [评分与配对区间](SCORES.json)

## 哪些比较可以复核

对每条轨迹先平均 CERI 两次冻结分数，再与 Sauron 的作者流程配对。D.3 映射下，学习查证流程的联合分高 **13.59 个百分点**，按轨迹重采样的 95% 区间为 **+8.70 至 +18.50**。合作者流程高 **12.23 个百分点**，区间为 **+7.47 至 +17.11**。取原始位置时，两者分别高 12.08 和 11.02 个百分点。在预先指定的 77 条上，映射后的 Sauron 为 14.39%，学习查证两轮为 24.55%、25.15%。排除以前复用的两条试跑后，剩余 115 条的对应分数为 14.15%、27.26%、28.11%。这些轨迹以前用于开发；配对区间反映轨迹之间的差异，外部方法只采样了一轮。[分组与置信区间](SCORES.json)

基线固定在作者提交 `4b65f4e`，核对其验证器源码，保留规划、调查、独立检查与最终判定的顺序。适配器根据公开附录为 21 类错误分别设定判据，其中两个缺少原文定义的类别采用补充说明。两套系统读取同一批公开轨迹。可定位的 623 个工具调用中，291 个缺失原始返回值；模型可以看到缺失状态。各方都只读取记录。单例有 21 项、全量有 2,457 项判定。116 条全部判完，一条在 107 次调用后触及单次请求预留上限，保留其 9 项已作出的判定和全部标注，最终合计完成 2,445 项。只在 116 条完成全部判定的轨迹上复核，映射后的 Sauron 为 14.63%，学习查证两轮为 27.89%、29.02%。[固定源码](https://github.com/rsanayei/Sauron/tree/4b65f4e4b13735966c05bad86cf8c94e4243b9a0) · [接口与源数据覆盖](../20261119_sauron_gaia_adapter/ADAPTER_CHECK.json)

各方均关闭思考，温度为零，单次输出最多 4,096 token。CERI 每条轨迹最多七次调用和 360,000 token，两轮学习查证实际各使用 819 次调用、7,149,579 和 7,134,372 token。Sauron 在相同七次调用边界时已消耗 5,739,032 token，117 条均尚无正式接受的最终判定。该行只说明原作者的调度到第七次调用时完成了什么。给足登记的作者流程预算后，每条实际使用 43 至 313 次调用，中位数为 85。全部 12,215 次共 133,945,803 token，其中 206 次和 2,053,995 token 来自两条已有试跑，新取得的 12,009 次共 131,891,808 token。人民币实付需看服务方账单。所有已发送请求均取得有效用量记录。[逐次计量与七次调用边界](PREDICTIONS.json) · [CERI 冻结实跑](../20261119_trail_reader_choice/RESULTS_zh.md)

这次外部比较不能单独解释 CERI 哪个组件贡献了分数。同一批次把学习查证换为手写查证，两次联合分一升一降。后来独立从第一步新采样的两轮，在原始位置上，要求展示实际采用证据的候选分别比同轮合作者低 0.1660 和 0.0152 个百分点。外部对照的领先，与相对合作者或手写查证的增益，要分别核对。[实际采用证据与两轮消融](../20261119_trail_value_use/RESULTS_zh.md)

## 队友如何复核

全部 117 条的作者流程都已在禁止联网的情况下从原回执重新执行。公开材料包含逐题预测、证据与请求的散列、完成状态、调用量和分数。原始会话与鉴权信息保存在当地。固定版本的官方评分函数交叉检查了 2,340 条逐题指标和 100 组汇总。[完整离线复演](REPLAYED.json) · [官方评分核对](OFFICIAL_CHECK.json) · [原版评分程序](https://github.com/patronus-ai/trail-benchmark/blob/0ffbed9db859b4a66250dc783fa4dccf86869595/benchmarking/calculate_scores.py)

从研究分支下载本目录及同级的 `20261119_sauron_gaia_adapter`、`20261119_trail_fresh_prefix`、`20261119_trail_reader_choice`。在下面的 PowerShell 命令中将 `PILOT`、`PARENT`、`READER` 替换为这三个目录。`TRACES`、`LABELS`、`SCORER` 分别为官方 GAIA 原始轨迹、评分标注、固定版本的评分脚本。第一条评分命令从已发布预测直接核实结果，需安装 NumPy 和 scikit-learn；不会产生 API 请求。`AUTHOR` 指上文固定的作者源码，`CONFIG` 为含本地 DeepSeek `.env` 的目录，`MY_RUN` 为独立输出目录。后三条供有额度时从头重新采样，包含原来两条试跑轨迹在内的全部 117 条都会从头生成。只有 `run` 阶段发起模型请求，新的抽样可以得到不同分数。

~~~powershell
$env:CERI_SAURON_PILOT='PILOT'
python -I -B scripts/score_full.py scores --kit . --parent PARENT --reader READER --traces TRACES --labels LABELS --scorer SCORER
python -I -B scripts/fresh_full.py run --pilot PILOT --parent PARENT --reader READER --traces TRACES --author AUTHOR --work MY_RUN --config-dir CONFIG
python -I -B scripts/fresh_full.py replay --pilot PILOT --parent PARENT --reader READER --traces TRACES --author AUTHOR --work MY_RUN
python -I -B scripts/fresh_full.py grade --pilot PILOT --parent PARENT --reader READER --traces TRACES --author AUTHOR --work MY_RUN --labels LABELS --scorer SCORER
~~~
