# Retail 40/40 frozen snapshot

This folder preserves the November 18, 2026 τ²-Bench Retail development run. It contains the exact agent and native-runner source, paired results, a budget and input manifest, and intervention records for cases 27, 38 and 39.

| Version | Strict success | Model calls | Tokens |
| --- | ---: | ---: | ---: |
| Native agent | 39/40 | 648 | 2,998,833 |
| Retail verification repair | 40/40 | 644 | 2,999,000 |

Both arms used the same 40 tasks in the same order, seed 626729, DeepSeek Flash for agent, user and auxiliary judge, and the same evaluator and budget. All 40 results were scored. The native agent missed case 27. The updated agent intervened before a same-order return/exchange conflict on case 27, grounded the cancellation prompt on case 38, and asked for the account ZIP before the move after a failed identity lookup on case 39. Case 71 passed with a user turn that explicitly retained the address change. The final patch targeted verification. This split was inspected during development, so the scores record one matched development run.

## Contents

- `source/` contains the byte-preserved agent and native evaluator runner dependencies.
- `records/PROTOCOL.json` contains the full protocol, with the original machine paths translated to logical paths.
- `records/INPUT_SHA256.json` pins the bundled source and required τ² source/data files.
- `records/RESULTS.json`, `records/BASELINE_RESULTS.json` and `records/TARGETED_39.json` contain scored rows and usage.
- `records/MECHANISM_AUDIT.json` contains the executed intervention records and trace source handles.

## Verify or run

Use Python 3.12 or 3.13. The evaluation used local τ² version `1.0.1`, LiteLLM `1.81.11` and Pydantic `2.13.5`. The manifest identifies the required τ² checkout bytes. Install its dependencies in your environment.

```text
python -B reproduce.py
python -B reproduce.py --tau2-root /path/to/tau2-bench
```

The first command checks source hashes and recomputes recorded totals. The second also checks the τ² input files and imports the frozen agent and runtime. These checks make no model requests. To run a fresh evaluation, set `DEEPSEEK_API_KEY` in the environment and add `--run NEW_RUN_LABEL` to the second command. The entry point creates a separate output directory under `source/studies/` and uses the frozen metering and no-retry behavior. Full conversations and credentials stay outside this archive.
