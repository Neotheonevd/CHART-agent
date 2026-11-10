# CoREx RSI

This private repository contains the CoREx framework built on v28. It uses grounded experience, reusable skills, and a planner that chooses which evidence to collect next. The relation expert proposes competing explanations. The Reader retrieves original source spans and an independent Judger checks the two predictions before the framework changes the attribution.

## Current τ2 repair handoff

The frozen joint-evidence planner and the learned stopping version both repair **68/90** cases on the sealed τ2 development traces. The learned version saves 13 evidence reads and 4 native replays. Start with the [handoff notes](v28_upgrade/experiments/tau2_joint_planner_68_20261110/README.md) and open any case from the [replay index](v28_upgrade/experiments/tau2_joint_planner_68_20261110/CASE_INDEX.md).

## Entry points

- `v28_upgrade/run_framework_ablation.py` runs the matched offline attribution ablation. The full configuration and the controls share the same initial policy and per-case caps. The three switches disable the contrastive decision rule, planner experience, or Reader skill updates. The combined no-RSI control disables both update paths.
- `v28_upgrade/run_three_capability_trial.py` runs the original three-capability experiment. `v28_upgrade/run_repair_comparison.py` runs the native repair comparison against the archived repair reference.
- `v28_upgrade/run_tau2_planner_component_ablation.py` isolates the effect of explanation comparison or inherited procedural notes on the same τ2 repair cohort. The [repair handoff](v28_upgrade/experiments/tau2_planner_handoff_20261110/README.md) records the results, frozen inputs, and experiment entry points.
- `v28_upgrade/run_tau2_adaptive_evidence_planner.py` implements scoped joint evidence checks and candidate switching. `v28_upgrade/run_tau2_learned_stopping_ablation.py` fits the stopping rule on the earlier failure traces and runs the cumulative ablation.

The attribution ablation uses the frozen 76/184 Joint v28 reference as its starting point. On the historical development 32, all arms obtained 12/32 Joint in a conditional offline replay. The full arm made six skill updates. Twelve later cases used a changed read action and eleven used a reordered plan. Only one full-arm case had a reusable independent evidence judgment and no final recorded judgments matched the new context, so this run measures execution changes and cannot determine the effect on attribution accuracy. See `v28_upgrade/experiments/framework_ablation_20261110/RESULTS.json`.

## Local inputs

The runners require local benchmark data, raw frozen checkpoints and response tapes. Those inputs, credentials and runtime state stay local. The handoff folders contain published prediction summaries and redacted native replay receipts. The files under `implementation/` and `upgrade_v2/` are runtime dependencies of the current version. Earlier standalone versions are available in Git history.
