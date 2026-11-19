# τ²-Bench Retail 的 40 题、基线与精确运行版本

合作者归档中的 **39/40 和 40/40 均可从逐题记录复算**。两组使用官方 Retail 划分里相同的 40 道 test 题，顺序相同，只有第 27 题由失败变成功。合作者开发时看过这一划分，包括专门针对第 39 题的一轮修改。它给出了同一开发条件下的上限，同时也提供了可比较的成功率、调用量和复现波动。

| 归档记录 | 严格成功 | 模型调用 | token |
| --- | ---: | ---: | ---: |
| 原生客服 | 39/40 | 648 | 2,998,833 |
| 加入合作者的验证修复 | 40/40 | 644 | 2,999,000 |

两组均有 40 个完整判分，未决和预留调用均为 0。成功的第 27 题涉及同一订单退货和换货互斥，先办一项会改变订单状态并阻断另一项，修复代理先让用户选。第 38 和 39 题也有干预记录，但原生组这两题已成功。各组的完整请求与回复未随该快照发布，以上是从冻结输出复算出的结果。[合作者的冻结材料](https://github.com/Neotheonevd/corex-rsi/tree/bdffd3ccfeabd8c48f3844e0476269a8298c4bb4/v28_upgrade/experiments/retail_40of40_20261118)

## 怎样找到可运行的官方版本

直接取合作者 README 标注的 v1.0.1 标签，会通过任务、划分、数据库、政策、默认客服、零售工具和自然语言评分器七项哈希，却在 `src/tau2/runner/batch.py` 处停止。我们比较了官方主线对该文件的 13 次修改，找到了提交 `937fe68bbcc41b81dd1471dea385224ae0662148`。在该提交的独立工作副本，合作者列出的 **8/8 项**全部逐字节匹配。研究机原有的 Airline v0.1.2 副本只匹配 2 项。[可复现的官方提交](https://github.com/sierra-research/tau2-bench/tree/937fe68bbcc41b81dd1471dea385224ae0662148) · [v1.0.1 标签所在提交](https://github.com/sierra-research/tau2-bench/tree/fc0055dc4e0a316c3f83133267fbd6faaa770992)

官方数据一共 114 题，其中 train 74 题、test 40 题，两组没有重叠。合作者的题序与官方 test 数组完全相同。任何方法在同一轮 40 题上能达到的最高严格成功数就是 40。要比较满分方法，可测多轮成功率和相同成功数下的调用成本。额外使用 74 题时，应保留官方 train 名称并披露训练暴露。[官方 Retail 划分](https://github.com/sierra-research/tau2-bench/blob/937fe68bbcc41b81dd1471dea385224ae0662148/data/tau2/domains/retail/split_tasks.json)

## 在另一台机器上核验

本目录的 `fetch_peer.py --out peer` 用已登录的 GitHub CLI 取得合作者精确提交的 54 个文件，并逐个校验 Git blob。使用 `audit.py`，传入该目录、上面的匹配官方提交及原标签所在工作副本，即可独立重算每组分数和调用数、配对题号、官方划分和八项摘要。

```text
python -B fetch_peer.py --out peer
python -B audit.py --peer peer --official tau2-matched --tag tau2-v101 --out local-audit.json
```

另一次独立真实评测已冻结两组的题序、种子、模型、供应商参数、评分器和资源上限。用合作者的原生客服与验证修复两个入口，各完整运行这 40 题。所有客服、模拟用户和辅助评判均使用 DeepSeek Flash，两组各自生成新回复。此处的表格仅报告合作者的归档数据。独立运行的协议与带回执记录的入口在同目录 `fresh` 下。
