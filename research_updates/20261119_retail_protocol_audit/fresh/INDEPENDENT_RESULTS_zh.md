# τ²-Bench Retail 40 题独立复现

2026 年 11 月 19 日。我们用合作者冻结的原生客服和完整修复代理，重新生成了两组各 40 场对话。**原生客服 32/40，修复代理 38/40。** 在合作者归档中，两组分别是 39/40 和 40/40。这次重跑保留了修复组领先的方向，离归档满分还差 2 题。两组重新抽取了客服、模拟用户和评判回复，因此组间净差 6 题不能独立证明某项规则的贡献。[合作者冻结版本](https://github.com/Neotheonevd/corex-rsi/tree/bdffd3ccfeabd8c48f3844e0476269a8298c4bb4/v28_upgrade/experiments/retail_40of40_20261118) · [逐题对照](COMPARISON.json)

| 模型回复来源 | 客服版本 | 官方严格成功数 | DeepSeek 调用 | 回执 token |
| --- | --- | ---: | ---: | ---: |
| 合作者归档 | 原生客服 | 39/40 | 648 | 2,998,833 |
| 合作者归档 | 完整修复 | 40/40 | 644 | 2,999,000 |
| 本次独立生成 | 原生客服 | 32/40 | 652 | 3,039,833 |
| 本次独立生成 | 完整修复 | 38/40 | 653 | 3,039,673 |

## 冻结了什么

官方 Retail 共 114 题。两组都按官方 test 的顺序跑完 40 题。合作者曾在这组题上开发。这里检验同题复现能力，跨任务泛化仍需单独评估。我们找到的官方提交逐字节匹配合作者列出的 8 份输入，包括数据、划分、工具和评分代码。另核验了用户模拟器的 4 份官方指南。首次启动缺少其中一份，40 题全部在第一次请求前终止，0 次调用、0 题判分。补全文件后，两组从新目录开始。独立实跑的 80 题均取得官方判分。[上游精确提交](https://github.com/sierra-research/tau2-bench/tree/937fe68bbcc41b81dd1471dea385224ae0662148) · [零调用启动记录](INITIAL_ATTEMPT.json)

两组的模型入口都是 `deepseek/deepseek-flash`，SDK 回执返回 `deepseek-flash`。1,305 份回执的系统指纹相同。请求温度均为 0，关闭思考，每次最多输出 2,048 token。客服与模拟用户请求携带种子 626729，辅助评判的请求省略了种子字段。每题至多 200 步，每个角色至多 60 次、120 万 token。每组完整保留 11 个需自然语言判定的任务、15 项实际断言。价格防护阈值是每组 3 美元。本次可以核实 **1,305 次新调用、6,079,506 token**，供应商账单金额尚无凭据。[实际请求设置](MODEL_REQUEST_SETTINGS.json) · [运行环境](RUNTIME.json) · [冻结协议](PROTOCOL.json)

## 哪些题发生变化

完整修复组成功、原生组失败的有 **7 题**，题号为 5、27、32、56、74、108、111。反方向有 **1 题**，题号为 100。第 38 题两组都失败，另外 31 题两组都成功。

完整修复实际干预了 4 题。第 27、86 题触发写操作前置条件检查，第 38 题触发取消原因澄清，第 39 题触发搬家后的账户邮编核验。7 个改善里，只有第 27 题同时出现在这份干预记录中。合作者归档中的第 27 题触发的是退换货优先级澄清，同一题号可以走出不同的解决路径。[修复组逐题干预](verification/AUDIT.json) · [历史干预](../AUDIT.json)

两组每道题发出的首个模拟用户请求逐字节同摘要，模型设置和供应商指纹也一致。**27/40 题的首条模拟用户回复已经不同**。核对使用回复正文、工具名与参数及结束原因，排除了回复 ID 和耗时。这些分歧发生在客服使用任何修复规则之前。后续四项消融分别拿掉一个规则，复用同一对话直到首个请求分叉，再从该处重新调用 DeepSeek。[首次回复对照](FIRST_REPLY.json) · [四项消融的预登记提交](https://github.com/Neotheonevd/corex-rsi/blob/66857d6fcb5c3a4b65fc73802f17c56a42449bdc/research_updates/20261119_retail_protocol_audit/fresh/component_protocol.json)

## 为什么失分

原生组的 8 个失败、修复组的 2 个失败都来自最终数据库状态，全部自然语言断言通过。我们在评分结束后重建预测数据库和官方目标数据库，按字段对齐差异。第 38 题两组都取消了订单，唯一差异是订单的 `cancel_reason`。进一步核对对话发现，两组模拟用户都明确选择“下错单”，客服按用户选择写入，冻结评测期望的却是“不再需要”。官方评分仍记 0。第 100 题只有修复组失败，差异涉及订单商品和付款记录，这题没有触发修复规则。原生组的第 111 题只差地址，第 74 题只差付款记录。[原生组字段差异](native/DB_DIAGNOSIS.json) · [修复组字段差异](verification/DB_DIAGNOSIS.json) · [第 38 题的授权与回执](components/CASE_PATHS.json)

## 队友怎样核验

下载本目录与上一级的 `AUDIT.json` 后，运行下面的命令即可从逐题记录和逐笔摘要检查表中数字、任务顺序、角色调用、token 和配对变化。它只使用 Python 标准库，耗用 0 次 API。

```sh
python -B compare.py --check
```

两份完整 SDK 证据包保存在研究机，文件名为 `native_sdk_evidence.zip`、`verification_sdk_evidence.zip`。每份都从单独的空目录解包，在断网条件下重新执行官方环境与评分器，并核对每一笔请求与原有结果。两份 ZIP 的 SHA-256、文件数、成功数和回执数均在对应目录可查。GitHub 提供代码、逐题结果和回执摘要。[原生组还原校验](native/RESTORE_CHECK.json) · [修复组还原校验](verification/RESTORE_CHECK.json)

要从 ZIP 原生重放，可将两份 ZIP 放入 `COREX_RETAIL_OUT` 指定的目录，在其中的 `native`、`verification` 子目录分别放入对应的 `LOCAL_EVIDENCE.json`、`AUDIT.json` 和 `RECEIPTS_HASHED.json`。配置下段的 `COREX_RETAIL_INPUT` 后运行下面两条命令。离线入口能在 Windows 禁用回环连接的环境里关闭空闲 SDK 客户端并正常退出。[离线入口](offline_replay.py)

```sh
python -B offline_replay.py restore native
python -B offline_replay.py restore verification
```

若要重新向供应商采样，使用上一级 `fetch_peer.py --out <输入目录>/peer` 取得冻结代码，把完整上游匹配提交放在同一输入目录的 `official_peer` 下。将 `COREX_RETAIL_INPUT` 指向该输入目录，将 `COREX_RETAIL_OUT` 指向新的输出目录，`COREX_ENV_FILE` 指向本机的 DeepSeek 配置。按本次的 Python 3.12.13 与依赖版本，依次执行 `run_pair.py prepare`、`runtime_check.py native`、`runtime_check.py verification`、`run_pair.py native` 和 `run_pair.py verification`。最后两步会产生新的费用和对话。合作者未公布完整的依赖版本清单和历史原始回复，本次两组之间的控制和同回执重放均已核验。[实跑入口](run_pair.py) · [环境版本](RUNTIME.json)
