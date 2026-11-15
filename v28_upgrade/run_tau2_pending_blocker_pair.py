"""Evaluate the blocker guard at the two frozen automatic escalation points."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from tau2.data_model.message import UserMessage
from tau2.runner.build import build_orchestrator

import run_tau2_persistent_checkpoint13 as runner
from v28_rsi import tau2_pending_blockers as guarded
from v28_rsi.tau2_dialogue_planner_feedback import visible_messages

live = runner.live
PRIOR = runner.STUDIES / "tau2_persistent_full114_20261115"
OUT = runner.STUDIES / "tau2_pending_blocker_pair_20261115"
CASES = (64, 92)


def archive(case):
    return PRIOR / "ceri_graph_abc" / f"{case-1:03d}" / "TRAJECTORY.json"


def select_archive():
    fallback = runner.archived
    runner.archived = lambda case: runner.ADAPTER.validate_python(
        live.read(archive(case))["messages"]) if case in CASES else fallback(case)
    runner.OUT = OUT
    runner.PersistentRepairAgent = guarded.PendingBlockerAgent
    runner.register_persistent = guarded.register


def prepare():
    if (OUT / "STARTED.json").exists():
        raise RuntimeError("Already started")
    origin = live.read(PRIOR / "PROTOCOL.json")
    setup = live.read(runner.OUT / "PROTOCOL.json")
    paths = [Path(__file__), Path(runner.__file__), Path(guarded.__file__),
             PRIOR / "PROTOCOL.json", PRIOR / "RESULTS.json", runner.OUT / "PROTOCOL.json"]
    select_archive()
    runner.register((runner.PROFILE,))
    guarded.register((runner.LEARNED_PROFILE,))
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    rows = []
    for case in CASES:
        paths.append(archive(case))
        full = runner.archived(case)
        turn = next(i for i, message in enumerate(full)
                    if any(c.name == "transfer_to_human_agents"
                           for c in getattr(message, "tool_calls", None) or ()))
        prefix = full[:turn]
        assert isinstance(prefix[-1], UserMessage)
        direction = guarded.before_handoff(visible_messages(prefix))
        assert direction is not None and direction[0] == "roaming"
        calls = full[turn].tool_calls
        assert len(calls) == 1
        row = {"case": case, "task_id": origin["sample"][case-1],
               "full_prefix_length": len(prefix),
               "history_hash": runner.digest(runner.ADAPTER.dump_python(prefix, mode="json")),
               "fixed_tools": [[calls[0].name, calls[0].arguments]],
               "learned_question": direction[2].content, "pending_blocker_evidence": direction[1]}
        task = runner.start_task(tasks, row)
        hashes = []
        for profile in (runner.PROFILE, runner.LEARNED_PROFILE):
            branch = build_orchestrator(runner.config(setup["paired_seed"], setup["max_steps"], profile),
                                        task.model_copy(deep=True))
            branch.initialize()
            assert not branch.done
            hashes.append(runner.start_hash(branch))
        assert hashes[0] == hashes[1] and all(hashes[0].values())
        assert guarded.before_handoff([*visible_messages(prefix),
                                       UserMessage(role="user", content="Please transfer me to a human.")]) is None
        row["state_hashes"] = hashes[0]
        rows.append(row)
    protocol = dict(setup, cases=rows,
                    scope="Controlled rescue from the two original automatic handoff checkpoints",
                    batch_call_cap=len(rows)*4*live.CALLS_PER_ROLE,
                    batch_token_cap=len(rows)*4*live.TOKENS_PER_ROLE,
                    pins={**setup["pins"], **{str(path.resolve()): live.sha(path) for path in paths}})
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print("Strict restoration and open blocker verified for", CASES, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    if parser.parse_args().phase == "prepare":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline preflight")):
            prepare()
    else:
        select_archive()
        runner.run()
