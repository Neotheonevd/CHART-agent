# 数据与复现

## Who&When

从 [Who&When 上游固定提交](https://github.com/ag2ai/Agents_Failure_Attribution/tree/1bcbbd96ba563400cededae6189833b8ea59dcae) 获取轨迹。将下载目录传给输入准备脚本。它支持按 `Algorithm-Generated/1.json` 分组保存的数据，也支持 `Algorithm-Generated-1.json` 形式的平铺目录。生成的文件会和冻结协议的 SHA-256 比较。归因标签由原始评分器在推理后读取。

```bash
python -I -S -B scripts/prepare_who_when.py /path/to/WhoWhen
```

如需复跑固定回复，将原归档的 `historical/` 放在 `src/who_when/` 下，再从仓库根目录执行以下命令。原归档回复单独存放。

```bash
python -I -S -B src/who_when/reproduce.py replay
```

如需新采样，在本地设置 `DEEPSEEK_API_KEY`，每次独立试验使用一个空输出目录。重复使用相同目录继续原来的调用账本。

```bash
python -I -S -B src/who_when/reproduce.py live --out output/who-run-01
python -I -S -B src/who_when/reproduce.py score --out output/who-run-01
```

## τ²-Bench Telecom

环境与原生任务由 [τ²-Bench](https://github.com/sierra-research/tau2-bench) 提供。论文成绩对应 `run_tau2_carrier_full.py`，组件位于 `v28_rsi/tau2_carrier_execution.py` 等模块。历史 runner 依赖当时的原生环境、前序检查点和冻结任务清单，入口见 [基准配置](../configs/benchmarks.json)。仓库内的奖励文件可以独立重算表格中的分母与成功数。

## TRAIL-GAIA

轨迹和错误类别定义见 [TRAIL 上游项目](https://arxiv.org/abs/2505.08638)。论文使用其 117 条 GAIA 轨迹。历史 runner 依赖过滤后的上游轨迹、评分标注和各对照的固定回复。仓库带有其评分与实验入口，以及可直接汇总的逐轨迹指标。
