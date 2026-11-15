"""Continue held-out fixed-policy failures after the 13-pair efficiency gate."""

import argparse
from pathlib import Path
from unittest.mock import patch

from tau2.data_model.message import UserMessage
from tau2.runner.build import build_orchestrator

import run_tau2_persistent_checkpoint13 as runner
from v28_rsi.tau2_dialogue_planner_feedback import visible_messages
from v28_rsi.tau2_directional_learning import PlannerExperience, final_feedback
from v28_rsi.tau2_persistent_repair import register, replace_redundant_quota, reuse_credit

live = runner.live
STAGE1 = runner.OUT
OUT = runner.STUDIES / "tau2_persistent_new_failures_20261115"


def gated():
    scores = live.read(STAGE1 / "RESULTS.json")
    if (scores["n_paired_scored"] != 13 or scores["success"]["learned"] != 13
            or scores["quota_reads"]["learned"] >= scores["quota_reads"]["fixed"]):
        raise RuntimeError("The original 13 checkpoints did not pass the efficiency and success gate")


def switch_source(protocol):
    fallback = runner.archived
    sources = {row["case"]: Path(row["archive"]) for row in protocol["cases"]}

    def archived(case):
        if case in sources:
            return runner.ADAPTER.validate_python(live.read(sources[case])["messages"])
        return fallback(case)

    runner.archived = archived
    runner.OUT = OUT


def prepare():
    gated()
    original = live.read(STAGE1 / "PROTOCOL.json")
    canonical = live.read(runner.SOURCE / "PROTOCOL.json")["sample"]
    excluded = {row["task_id"] for row in original["cases"]}
    excluded.update(canonical[i-1] for i in original["training_cases"])
    stream = PlannerExperience(runner.LEARNED_PROFILE)
    for i in original["training_cases"]:
        stream.observe(i-1, final_feedback(runner.archived(i)))
    cases = []
    result_sources = []
    # Prefer failures of the same fixed variant, then earlier frozen fixed runs.
    for name in ("tau2_directional_recovery_20261115", "tau2_feedback_comparison_20261114",
                 "tau2_planner_revision_base114_20261114", "tau2_stopping_base114_20261113"):
        for arm in ("ceri_graph_ab", "ceri_graph_a"):
            for path in sorted((runner.STUDIES / name / arm).glob("*/RESULT.json")):
                row = live.read(path)
                task_id = row["task_id"]
                trace = path.with_name("TRAJECTORY.json")
                if (task_id in excluded or task_id not in canonical or not row["scored"]
                        or row["success"] or not trace.exists()):
                    continue
                messages = runner.ADAPTER.validate_python(live.read(trace)["messages"])
                for i, reply in enumerate(messages):
                    if reply.role != "assistant" or not any(c.name == "get_data_usage"
                            for c in reply.tool_calls or ()) or not messages[:i]:
                        continue
                    history = visible_messages(messages[:i])
                    if not history or not isinstance(messages[i-1], UserMessage):
                        continue
                    credit = reuse_credit(history, stream)
                    if not credit:
                        continue
                    alternative = replace_redundant_quota(history, reply, credit)
                    if alternative is reply:
                        continue
                    cases.append({
                        "case": canonical.index(task_id)+1, "task_id": task_id,
                        "archive": str(trace.resolve()), "old_failure": str(path.resolve()),
                        "full_prefix_length": i,
                        "history_hash": runner.digest(runner.ADAPTER.dump_python(messages[:i], mode="json")),
                        "fixed_tools": [[c.name, c.arguments] for c in reply.tool_calls],
                        "learned_question": alternative.content,
                    })
                    result_sources.extend((path, trace))
                    excluded.add(task_id)
                    break
    if not cases:
        raise RuntimeError("No distinct old failures met the frozen action-change conditions")
    protocol = dict(original, cases=sorted(cases, key=lambda row: row["case"]))
    switch_source(protocol)
    runner.register((runner.PROFILE,))
    register((runner.LEARNED_PROFILE,))
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    for row in protocol["cases"]:
        task = runner.start_task(tasks, row)
        hashes = []
        for profile in (runner.PROFILE, runner.LEARNED_PROFILE):
            branch = build_orchestrator(runner.config(protocol["paired_seed"], protocol["max_steps"], profile),
                                        task.model_copy(deep=True))
            branch.initialize()
            assert not branch.done
            hashes.append(runner.start_hash(branch))
        assert hashes[0] == hashes[1] and all(hashes[0].values())
        row["state_hashes"] = hashes[0]
    paths = [Path(__file__), STAGE1 / "PROTOCOL.json", STAGE1 / "RESULTS.json", *result_sources]
    protocol.update(pins={**original["pins"],
                          **{str(path.resolve()): live.sha(path) for path in paths}},
                    batch_call_cap=len(cases)*4*live.CALLS_PER_ROLE,
                    batch_token_cap=len(cases)*4*live.TOKENS_PER_ROLE,
                    next_gate="Positive net repair gain on fully scored held-out pairs")
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print("Strict native replay passed held-out cases", [row["case"] for row in protocol["cases"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    if parser.parse_args().phase == "prepare":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline preflight")):
            prepare()
    else:
        gated()
        switch_source(live.read(OUT / "PROTOCOL.json"))
        runner.run()
