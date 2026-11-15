# CERI

CERI (formerly CoREx) attributes and repairs agent failures. The evidence graph tracks how a suspected error originates, propagates, or is corrected. Local competing explanations identify the observation that would change the judgment, and the Reader retrieves the corresponding source spans. The repair graph tracks confirmed blockers, interventions, and goal retests. Its feedback guides which diagnostic or repair capability to improve and when a validated experience can be reused.

## Current evidence

- **Who&When (184 traces).** The later evidence-graph run reached 79 exact agent-and-step matches. The learning and fixed arms in that run tied at 79.
- **τ² Telecom (114 scheduled tasks).** In the finished persistent-repair run, 95 tasks had valid scores for all three arms. Fixed, component-experience, and graph-guided learning arms solved 91, 93, and 93. The learning arm changed the next action in 18 tasks. It solved 92 of the 94 tasks shared with the earlier 93/94 run.
- **τ² matched checkpoints.** In the 13-pair comparison, both methods solved 13 tasks, and quota reads fell from 15 to 11. The follow-up on three historical failures was 0/3 fixed versus 2/3 with reuse. The blocker guard rescued both of two separately selected automatic-handoff checkpoints. These development comparisons isolate specific mechanisms.
- **TRAIL-GAIA (117 traces).** The earlier span-based comparison scored 21.62% on joint location and category versus 21.17% for the batched holistic control. The new directional-read comparison and the full τ² blocker-guard evaluation were pending when this snapshot was prepared.

See the [curated results and paired counts](v28_upgrade/experiments/ceri_evidence_graph_20261115/RESULTS.json).

## Current entry points

Run these from `v28_upgrade/` with the local inputs of the corresponding study.

| Experiment | Entry point |
|---|---|
| Who&When evidence flow and Reader-policy ablation | `run_who_edge_rsi.py`, `run_who_reallocated_stop.py` |
| TRAIL-GAIA relation-directed reads | `run_trail_graph_coverage_queue.py` |
| τ² account evidence reuse | `run_tau2_persistent_checkpoint13.py`, `run_tau2_persistent_new_failures.py` |
| τ² retained-blocker repair and full evaluation | `run_tau2_pending_blocker_pair.py`, `run_tau2_pending_blocker_full.py` |
| τ² offline repair checks and full-run audit | `audit_tau2_persistent_repair.py`, `audit_tau2_persistent_full.py` |

The live runners require a local τ² checkout or public TRAIL data, frozen study inputs, and a configured DeepSeek API. Credentials, provider requests, local runtime state, and raw trajectories stay local. The historical [68/90 repair handoff](v28_upgrade/experiments/tau2_joint_planner_68_20261110/README.md) remains available for reproduction with its original protocol.
