# Argus scheduler editor: reproducibility audit

The archived `VERSIONED_POLICY_EDITOR_RESULT.json` is retained as a historical report, not as a validated score result.

Host reproduction of the corresponding editor source failed before the experiment ran:

- Running `versioned_policy_editor.py --out ... --workspace ...` did not apply the workspace override before import and failed with `ModuleNotFoundError: draft_rsi`.
- Adding the local `formal_edit` directory to `PYTHONPATH` then failed because `draft_rsi.source_actions` does not export `separating_terms`.
- The source also calls `relation_experiment.configure_trial()` and `trial_state()`, which are absent from the checked-in module.

The archived report claims 32 traces, 58 versus 52 attempted read slots, and unchanged decisions. It makes no accuracy claim. Independently, the 32-case fixture and `public32` packets contain no attribution outcome fields (`mistake_agent`, `mistake_step`); they contain task-answer references only. Therefore this corpus cannot yield a valid attribution win/loss score without another independently adjudicated label set.

Keep the result as an audit trail only. Do not present its reviewer status as successful local reproduction, production integration, or RSI accuracy gain.
