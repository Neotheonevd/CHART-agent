# CERI

CERI (formerly CoREx) attributes and repairs agent failures. The evidence graph tracks how a suspected error originates, propagates, or is corrected. Local competing explanations identify the observation that would change the judgment, and the Reader retrieves the corresponding source spans. The repair graph tracks confirmed blockers, interventions, and goal retests. Its feedback guides which diagnostic or repair capability to improve and when a validated experience can be reused.

## Frozen paper evidence (2026-11-16)

- **Who&When.** CERI scored 116/184 agent, 82/184 step, and 79/184 joint. Turning off local competition gave 76/184 joint. The DeepSeek AgentRx NL adaptation and independent DeFA and EMFA implementations scored 66, 57, and 50 joint respectively. Budgets differ across implementations.
- **τ² Telecom.** Latest C solved all 95 scored tasks out of 114 scheduled. Historical A+B solved 94 and old C solved 93 on those same 95 tasks. Across all four methods' 82 common scored tasks, CERI solved 82, ReAct 66, the stock agent 65, and Reflexion 57. These are local matched results.
- **RSI mechanism.** The same actor at the same checkpoints reused current quota evidence and rechecked after a reported state change. Whole-suffix quota reads tied in the two stable cases. Both arms solved task 105 after the same fixed pre-transfer quota check.
- **TRAIL-GAIA.** The 117-trace relation-directed run scored 19.97% joint versus 20.25% for its local control. Third-dataset comparison remains exploratory.

See the [frozen results and coverage](v28_upgrade/experiments/ceri_frozen_20261116/MAIN_RESULTS.json), [historical τ² pairs](v28_upgrade/experiments/ceri_frozen_20261116/TELECOM_PAIRS.json), and [RSI checkpoint results](v28_upgrade/experiments/ceri_frozen_20261116/RSI_CHECKPOINTS.json). SHA-256 pins identify the local runs and raw log archive.

## Current entry points

Run these from `v28_upgrade/` with the local inputs of the corresponding study.

| Experiment | Entry point |
|---|---|
| Who&When evidence flow and Reader-policy ablation | `run_who_edge_rsi.py`, `run_who_reallocated_stop.py` |
| TRAIL-GAIA relation-directed reads | `run_trail_graph_coverage_queue.py` |
| τ² account evidence reuse | `run_tau2_persistent_checkpoint13.py`, `run_tau2_persistent_new_failures.py` |
| τ² frozen 95/95 and update-only checkpoint control | `run_tau2_carrier_full.py`, `run_tau2_carrier_update_control.py` |
| τ² retained-blocker repair and full evaluation | `run_tau2_pending_blocker_pair.py`, `run_tau2_pending_blocker_full.py` |
| τ² offline repair checks and full-run audit | `audit_tau2_persistent_repair.py`, `audit_tau2_persistent_full.py` |

The live runners require a local τ² checkout or public TRAIL data, frozen study inputs, and a configured DeepSeek API. Credentials, provider requests, local runtime state, and raw trajectories stay local. The historical [68/90 repair handoff](v28_upgrade/experiments/tau2_joint_planner_68_20261110/README.md) remains available for reproduction with its original protocol.
