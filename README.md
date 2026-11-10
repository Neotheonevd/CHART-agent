# CoREx RSI

This private repository contains the CoREx framework built on v28. It uses grounded experience, reusable skills, and a planner that chooses which evidence to collect next. The relation expert proposes competing explanations. The Reader retrieves original source spans and an independent Judger checks the two predictions before the framework changes the attribution.

## Entry points

- `v28_upgrade/run_framework_ablation.py` runs the matched offline attribution ablation. The full configuration and the controls share the same initial policy and per-case caps. The three switches disable the contrastive decision rule, planner experience, or Reader skill updates. The combined no-RSI control disables both update paths.
- `v28_upgrade/run_three_capability_trial.py` runs the original three-capability experiment. `v28_upgrade/run_repair_comparison.py` runs the native repair comparison against the archived repair reference.
- `v28_upgrade/run_tau2_planner_component_ablation.py` isolates the effect of explanation comparison or inherited procedural notes on the same τ2 repair cohort. The [repair handoff](v28_upgrade/experiments/tau2_planner_handoff_20261110/README.md) records the results, frozen inputs, and experiment entry points.

The attribution ablation uses the frozen 76/184 Joint v28 reference as its starting point. On the historical development 32, all arms obtained 12/32 Joint in a conditional offline replay. The full arm made six skill updates. Twelve later cases used a changed read action and eleven used a reordered plan. Only one full-arm case had a reusable independent evidence judgment and no final recorded judgments matched the new context, so this run measures execution changes and cannot determine the effect on attribution accuracy. See `v28_upgrade/experiments/framework_ablation_20261110/RESULTS.json`.

## Local inputs

The runners require local benchmark data, frozen predictions and response tapes. These and all credentials and runtime state are kept outside the repository. The remaining files under `implementation/` and `upgrade_v2/` are runtime dependencies of the current version. Earlier standalone versions are available in Git history.
