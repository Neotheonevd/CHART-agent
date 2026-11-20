# Who&When 184 题复现包

把 `WhoWhen-reproduce.zip` 解压到任意空目录，进入解压后的目录。我们在 Python 3.12 上核验了以下命令。脚本只使用标准库。

```sh
python -I -S -B reproduce.py replay
```

这会从 184 条公开轨迹重新构造每次请求，核对完整请求字节，交给算法相应的原始回复，并重跑候选选择、按阶段分配预算和责任裁决。随后逐题核对最终预测及每一笔调用，封存预测后再评分。回放无需 API key。正常结果为官方文本解析 **83/184**，结构化精确匹配 **84/184**。所有输出在 `output/replay/`。

### 全新实跑

在本机设置环境变量 `DEEPSEEK_API_KEY`，然后运行以下命令。每次独立试验选用新的空输出目录。再次使用同一个目录会恢复原先的账本。服务端未明确返回的请求会留在账本中，供对账。

```sh
python -I -S -B reproduce.py live --out run-01
python -I -S -B reproduce.py score --out run-01
```

实跑以 `deepseek-flash` 调用 DeepSeek 的 `/chat/completions` 接口，关闭思考。首次诊断使用历史请求指定的 1024 个输出 token，上限之内的三个原生复核阶段分别允许 2048 个，原生复核温度为 0。首次诊断沿用历史请求，省略温度字段。48 条校准轨迹共用 136 次调用、885,501 token 的上限，136 条后续轨迹共用 379 次、1,839,721 token 的上限。阶段预算、执行顺序和题目分组都在 `inputs/`。新回复会改变后续请求和实际用量。

### 第二份实跑回执与组件消融

若同时下载了 `WhoWhen-fresh-receipts.zip`，将它解压到 `fresh-evidence/`。以下命令复放这次独立实跑的原始回复，并可在相同请求和回复下移除终局驳回溯源这一步。

```sh
python -I -S -B reproduce.py replay --evidence fresh-evidence --out output/fresh-replay
python -I -S -B reproduce.py ablate --out output/fresh-replay
```

也可对历史回放运行 `python -I -S -B reproduce.py ablate --out output/replay`。消融输出在相应目录的 `without_terminal_rejection/`，其中 `full_vs_without.json` 列出逐题得失。该消融只移除“根据终局驳回把责任移回原始陈述者”，保留内部局部比较、路由、调用顺序与预算。

### 对齐自己的结果

准备 UTF-8 JSONL 文件，每行一题，例如 `{"case":"Algorithm-Generated-1","agent":"责任人原名","step":3}`。无有效输出的题写 `{"case":"Algorithm-Generated-1","decision":null}`。两个分组的 184 个完整题号都要出现一次，步骤默认从 0 开始。如果自己的导出从 1 编号，显式传入 `--step-base 1`。

```sh
python -I -S -B reproduce.py compare peer.jsonl --out output/peer
```

`scores.json` 给出两个口径下每题的主体、步骤、联合正确性。`paired.json` 列出与历史预测相比新增和丢失的联合正确题。官方脚本分别报告主体和步骤准确率，本包用相同解析结果统计二者在同一道题上均正确的题数。官方正则会把 `Blu-Ray_Expert` 截为 `Blu`，这影响了历史结果的 `Algorithm-Generated-91`。

### 来源与证据

轨迹来自 Who&When 固定提交 `1bcbbd96`。模型可见内容包括公开问题、任务参考答案和对话轨迹，归因标签只供评分。归档时所有 184 题已有开发暴露。83 来自分阶段研究留存的真实模型回复，由完整请求字节唯一匹配，最后在统一预算下回放。83 表示这组特定回复的成绩；重新请求在线服务的成绩应单列。[数据和官方评分器](https://github.com/ag2ai/Agents_Failure_Attribution/tree/1bcbbd96ba563400cededae6189833b8ea59dcae)

`source/` 是固定的推理代码及提示模板，`historical/requests/` 保存完整请求，`historical/responses/` 保存原始回复。`historical/receipts.json` 逐次记录题号、阶段、序号、请求与回复 SHA-256、服务端请求标识、模型、指纹及 token 用量。`expected/` 保存回放后才用于校验的预测。`scoring/` 包含评分字段、原版评分器及上游许可证。`CHECKSUMS.json` 列出发布文件的哈希值。
