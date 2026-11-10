# CoREx RSI

Code snapshot for private collaboration.

- implementation: core CoREx and native repair adapters
- upgrade_v2: runtime and method implementation
- v28_upgrade: v28 integration, attribution and repair experiment runners, and tests

Local datasets, predictions, logs, API credentials, and Argus state are excluded. Some experiment runners require local datasets, frozen artifacts, and machine-specific paths before they can be run.

## 2026-11-10: Offline scheduler policy editor snapshot

Added `v28_upgrade/experiments/argus_policy_editor_32/` with the versioned policy editor and its independently reviewed 32-trace result. The editor changed one follow-up-read spending rule. It saved 6 attempted read slots (58 to 52), while all final decisions stayed unchanged. The run used no model calls, network, or gold labels and makes **no accuracy-improvement claim**. Treat this as an offline mechanism/resource-use result, not a benchmark score or a production integration.

The script expects the frozen public replay fixtures and the local `formal_edit` runtime via `--workspace`; those traces and workspace assets are intentionally not included in this code snapshot. Dataset files, prediction dumps, API credentials, Argus ledgers, and runtime state remain excluded.
