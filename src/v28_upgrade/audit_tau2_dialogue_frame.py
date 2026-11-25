"""Audit the official Telecom dialogue cohort without initiating any model calls."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from v28_rsi.additive_io import durable_save


HERE = Path(__file__).resolve().parent
STUDIES = HERE / "studies"
TAU2 = HERE.parent.parent / "初步实验" / "tau2-bench"
DATA = TAU2 / "data" / "tau2" / "domains" / "telecom"
RECORD_NAMES = {"cohort.json", "protocol.json", "frozen_reference.json", "selection.json", "results.json", "predictions_frozen.json"}
TASK_ID = re.compile(rb'\[(?:mms_issue|mobile_data_issue|service_issue)\][^"\r\n]{1,480}?\[PERSONA:[^\]]+\]')


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialization_fingerprint(task):
    state = task["initial_state"]
    # Treat the same initialization actions in a different order as potential overlap.
    canonical = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    data = {"data": state.get("initialization_data"), "messages": state.get("message_history"),
            "actions": sorted(canonical(a) for a in state.get("initialization_actions") or [])}
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def archive_ids(tasks):
    roots = (STUDIES, HERE.parent.parent / "corex-rsi-private-share" / "v28_upgrade" / "experiments")
    files = sorted(p for root in roots for p in root.glob("*/*.json") if p.name.lower() in RECORD_NAMES)
    matches = {}
    for path in files:
        ids = {value.decode("utf-8") for value in TASK_ID.findall(path.read_bytes())}
        for task_id in ids.intersection(tasks):
            matches.setdefault(task_id, []).append(path.relative_to(HERE.parent.parent).as_posix())
    return files, matches


def main():
    os.environ["TAU2_DATA_DIR"] = str(TAU2 / "data")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    with patch("socket.socket.connect", side_effect=AssertionError("Offline frame audit")), patch(
        "socket.socket.connect_ex", side_effect=AssertionError("Offline frame audit")
    ):
        from tau2.config import DEFAULT_LLM_USER, DEFAULT_LLM_ARGS_USER, DEFAULT_MAX_STEPS, DEFAULT_SEED
        from tau2.domains.telecom.environment import get_environment, get_tasks

        task_path, split_path = DATA / "tasks.json", DATA / "split_tasks.json"
        tasks = {row["id"]: row for row in read(task_path)}
        splits = read(split_path)
        files, used = archive_ids(tasks)
        fingerprints = {task_id: initialization_fingerprint(task) for task_id, task in tasks.items()}
        used_states = {fingerprints[task_id] for task_id in used}
        frames = {}
        for name in ("base", "train", "test"):
            ids = [task.id for task in get_tasks(name)]
            if set(ids) != set(splits[name]) or len(ids) != len(splits[name]):
                raise ValueError(f"Official loader mismatch for {name}")
            rows = [{"task_id": task_id, "prior_id_match": task_id in used,
                     "prior_initialization_match": fingerprints[task_id] in used_states} for task_id in ids]
            overlapping = [row for row in rows if row["prior_id_match"] or row["prior_initialization_match"]]
            frames[name] = {"n": len(rows), "potential_overlap": len(overlapping),
                            "exact_overlap": sum(row["prior_id_match"] for row in rows), "tasks": rows}
        environment = get_environment()
        agent_tools = {tool.name for tool in environment.get_tools()}
        user_tools = {tool.name for tool in environment.get_user_tools()}
        if not {"get_data_usage", "enable_roaming"} <= agent_tools or not {
            "can_send_mms", "check_app_permissions", "toggle_roaming"
        } <= user_tools:
            raise ValueError("Unexpected Telecom tool ownership")
        frozen = STUDIES / "tau2_v4_81_frozen" / "FROZEN_REFERENCE.json"
        report = {"model_calls": 0, "installed_version": version("tau2"),
                  "tasks_sha256": sha(task_path), "splits_sha256": sha(split_path),
                  "frozen_v4_sha256": sha(frozen), "metadata_files_scanned": len(files),
                  "distinct_known_historical_tasks": len(used), "frames": frames,
                  "official_defaults": {"user_model": DEFAULT_LLM_USER, "user_args": DEFAULT_LLM_ARGS_USER,
                                        "max_steps": DEFAULT_MAX_STEPS, "seed": DEFAULT_SEED},
                  "skill_tool_ownership": {"agent": sorted(agent_tools & {"get_data_usage", "enable_roaming"}),
                                           "user": sorted(user_tools & {"can_send_mms", "check_app_permissions", "toggle_roaming"})}}
        target = STUDIES / "tau2_dialogue_preflight" / "FRAME_AUDIT.json"
        durable_save(target, report)
        print(json.dumps({name: {k: v for k, v in frame.items() if k != "tasks"} for name, frame in frames.items()}))


if __name__ == "__main__":
    main()
