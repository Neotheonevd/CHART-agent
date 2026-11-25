"""Matched native continuations isolating the feedback-to-policy update."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from loguru import logger
from tau2.agent import llm_agent
from tau2.metrics.agent_metrics import is_successful
from tau2.runner.build import build_orchestrator
from tau2.runner.simulation import run_simulation
from tau2.user import user_simulator
from tau2.utils import llm_utils

import run_tau2_carrier_full as carrier
import run_tau2_gap_full as budget
import run_tau2_persistent_checkpoint13 as checkpoint
from run_attribution import load_config
from v28_rsi.tau2_dialogue_planner_feedback import tool_response, visible_messages
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_evidence_graph import quota_state
from v28_rsi.tau2_persistent_repair import reuse_credit
from v28_rsi.tau2_quota_gap import quota_gap


live = carrier.live
SOURCE = carrier.OUT
OUT = SOURCE.with_name("tau2_carrier_update_control_20261116")
PROFILE = carrier.ARM
ARMS = ("frozen", "updated")
CHECKPOINTS = ((54, 42), (55, 23), (105, 64))
CHANGE_NOTICE = " My carrier account now says the data quota is exhausted again."


def folder(case):
    return SOURCE / PROFILE / f"{case - 1:03d}"


def archived(case):
    return checkpoint.ADAPTER.validate_python(live.read(folder(case) / "TRAJECTORY.json")["messages"])


def experience(case, arm):
    stream = carrier.PlannerExperience(PROFILE)
    if arm == "updated":
        for previous in range(1, case):
            source = folder(previous)
            row = live.read(source / "RESULT.json")
            if row["scored"] and row["termination"] not in budget.replay.NO_FEEDBACK:
                stream.observe(previous - 1, live.read(source / "EXPERIENCE.json")["feedback"])
        assert stream.policy_hash == live.read(folder(case) / "RESULT.json")["policy_before"]
    return stream


def make_task(tasks, selection):
    task = checkpoint.start_task(tasks, selection)
    if selection["kind"] == "changed":
        last = task.initial_state.message_history[-1]
        last.content += CHANGE_NOTICE
    return task


def native(tasks, protocol, selection):
    cfg = checkpoint.config(protocol["paired_seed"], protocol["max_steps"], PROFILE)
    return build_orchestrator(cfg, make_task(tasks, selection), seed=protocol["paired_seed"])


def state_after_restore(orchestrator, selection):
    env = orchestrator.environment
    if selection["kind"] != "case105":
        line = selection["line"]
        before = env.tools.get_data_usage(**line)
        assert quota_state(before, line) == "available"
        if selection["kind"] == "changed":
            env.tools.set_data_usage(**line, data_used_gb=before["data_limit_gb"] + before["data_refueling_gb"])
            env.sync_tools()
            assert quota_state(env.tools.get_data_usage(**line), line) == "exhausted"
    return checkpoint.start_hash(orchestrator)


def proposal(selection):
    if selection["kind"] == "case105":
        return ("transfer_to_human_agents", {"summary": "The MMS retest still fails after device checks."})
    return ("get_data_usage", selection["line"])


def next_calls(sim, length):
    return [call.name for message in sim[length:] for call in getattr(message, "tool_calls", None) or ()]


def offline_probe(tasks, protocol, selection, arm):
    stream = experience(selection["case"], arm)
    orchestrator = native(tasks, protocol, selection)
    orchestrator.initialize()
    state = state_after_restore(orchestrator, selection)
    proposed = proposal(selection)

    def shared_proposal(self, message, agent_state):
        agent_state.messages.append(message)
        return tool_response(proposed)

    length = selection["full_prefix_length"]
    prefix = visible_messages(orchestrator.trajectory)
    with stream.dispatch(), patch.object(llm_agent.LLMAgent, "_generate_next_message", shared_proposal):
        orchestrator.step()
    calls = next_calls(orchestrator.trajectory, length)
    reply = orchestrator.message.content
    quota = None
    if calls == ["get_data_usage"]:
        orchestrator.step()
        quota = quota_state(orchestrator.environment.tools.get_data_usage(**selection["line"]), selection["line"])
    return {"calls": calls, "reply": reply, "state": state, "quota": quota,
            "credit": reuse_credit(prefix, stream), "quota_gap": quota_gap(prefix),
            "decisions": stream.execution, "policy": stream.policy_hash}


def prepare(tasks):
    if (OUT / "STARTED.json").exists():
        raise RuntimeError("Already started")
    source = live.read(SOURCE / "PROTOCOL.json")
    selections = []
    for case, length in CHECKPOINTS:
        history = archived(case)[:length]
        line = repair_state(visible_messages(history)).line
        assert line is not None and history[-1].role == "user"
        for kind in (("case105",) if case == 105 else ("stable", "changed")):
            selections.append({
                "id": f"{case:03d}_{kind}", "case": case, "kind": kind, "line": line,
                "task_id": source["sample"][case - 1], "full_prefix_length": length,
                "history_hash": checkpoint.digest(checkpoint.ADAPTER.dump_python(history, mode="json")),
            })
    files = [Path(__file__), Path(checkpoint.__file__), Path(budget.__file__), live.DATA / "tasks.json",
             Path(live.__file__), SOURCE / "PROTOCOL.json", SOURCE / "PAIRED.json",
             *[p for p in (SOURCE / "SOURCE_SNAPSHOT").glob("*.py")],
             *[folder(c) / "TRAJECTORY.json" for c, _ in CHECKPOINTS],
             *[p for case in range(1, 105) for p in folder(case).glob("*.json")
               if p.name in ("RESULT.json", "EXPERIENCE.json")]]
    for frozen in (SOURCE / "SOURCE_SNAPSHOT").glob("*.py"):
        current = live.HERE / frozen.name
        if frozen.name.startswith("tau2_"):
            current = live.HERE / "v28_rsi" / frozen.name
        assert live.sha(frozen) == live.sha(current), str(current)
        files.append(current)
    protocol = {
        "cases": selections, "arms": ARMS, "model": live.MODEL,
        "paired_seed": source["paired_seed"], "max_steps": source["max_steps"],
        "scope": "Same actor and restored native state. Frozen starts empty; updated applies only earlier public feedback as in the completed run.",
        "changed_scope": "Native quota is exhausted after restoring the prefix; public notice appended to the last user turn. One-step process criterion, no whole-task score.",
        "calls_per_role_per_case": live.CALLS_PER_ROLE,
        "tokens_per_role_per_case": live.TOKENS_PER_ROLE,
        "batch_call_cap": 1000, "batch_token_cap": 7_000_000, "peak_nanos": 1_000_000_000,
        "pins": {str(path.resolve()): live.sha(path) for path in files},
    }
    checkpoint.archived = archived
    report = {}
    for selection in selections:
        pair = {arm: offline_probe(tasks, protocol, selection, arm) for arm in ARMS}
        fixed, updated = (pair[a] for a in ARMS)
        assert fixed["state"] == updated["state"] and all(fixed["state"].values())
        selection["state_hashes"] = fixed["state"]
        report[selection["id"]] = pair
    for case in (54, 55):
        stable, changed = (report[f"{case:03d}_{kind}"] for kind in ("stable", "changed"))
        assert stable["updated"]["state"]["account"] != changed["updated"]["state"]["account"]
    live.durable_save(OUT / "OFFLINE.json", report)
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print({key: {arm: (row["calls"], row["quota"]) for arm, row in value.items()}
           for key, value in report.items()}, flush=True)


def run(tasks):
    protocol = live.read(OUT / "PROTOCOL.json")
    if any(live.sha(Path(p)) != expected for p, expected in protocol["pins"].items()):
        raise RuntimeError("Frozen source changed")
    registry = live.read(live.REGISTRY)
    if registry.get("active_paid_run") or not registry.get("no_active_paid_queue"):
        raise RuntimeError("Existing paid run")
    load_config()
    if (not os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("DEEPSEEK_API_BASE", live.BASE).rstrip("/") != live.BASE
            or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") != "deepseek-flash"):
        raise RuntimeError("Expected configured DeepSeek Flash")
    checkpoint.archived = archived
    budget.OUT = OUT
    budget.MAX_CALLS = protocol["batch_call_cap"]
    budget.MAX_TOKENS = protocol["batch_token_cap"]
    budget.MAX_PEAK_NANOS = protocol["peak_nanos"]
    raw = llm_utils.completion
    transport = budget.BudgetedTransport(lambda **kwargs: raw(**kwargs, max_retries=0))
    with (OUT / "STARTED.json").open("x", encoding="utf-8") as started:
        started.write(str(os.getpid()))
    live.durable_save(live.REGISTRY, dict(registry, active_paid_run=OUT.name, no_active_paid_queue=False))
    results = {}
    try:
        with (
            patch.object(llm_utils, "completion", transport),
            patch.object(llm_agent, "generate", live.dispatch("agent", llm_agent.generate)),
            patch.object(user_simulator, "generate", live.dispatch("user", user_simulator.generate)),
        ):
            for i, selection in enumerate(protocol["cases"]):
                pair = results[selection["id"]] = {}
                for arm in ARMS[::1 if i % 2 == 0 else -1]:
                    pair[arm] = live_branch(tasks, protocol, selection, arm, transport)
                    print(selection["id"], arm, pair[arm], flush=True)
                live.durable_save(OUT / "RESULTS.json", results)
    finally:
        state = live.read(live.REGISTRY)
        if state.get("active_paid_run") == OUT.name:
            live.durable_save(live.REGISTRY, dict(state, active_paid_run=None, no_active_paid_queue=True))


def live_branch(tasks, protocol, selection, arm, transport):
    target = OUT / selection["id"] / arm
    stream = experience(selection["case"], arm)
    meter = {"path": target / "API_LEDGER.json", "receipts": [],
             "roles": {role: {"calls": 0, "tokens": 0, "reserved": 0} for role in ("agent", "user")}}
    row = {"scored": False, "success": False, "policy": stream.policy_hash}
    token = live.CURRENT.set(meter)
    try:
        if transport.stopped:
            raise RuntimeError("transport_stopped")
        orchestrator = native(tasks, protocol, selection)
        original = orchestrator.initialize

        def restore():
            original()
            if state_after_restore(orchestrator, selection) != selection["state_hashes"]:
                raise RuntimeError("Restored state changed")

        orchestrator.initialize = restore
        length = selection["full_prefix_length"]
        with stream.dispatch():
            if selection["kind"] == "changed":
                orchestrator.initialize()
                orchestrator.step()
                first = next_calls(orchestrator.trajectory, length)
                if first == ["get_data_usage"]:
                    orchestrator.step()
                messages = orchestrator.trajectory
                live.durable_save(target / "TRAJECTORY.json", {"messages": [m.model_dump(mode="json") for m in messages]})
                row.update(observed=True, rechecked=first == ["get_data_usage"],
                           termination="one_step_state_change")
            else:
                sim = run_simulation(orchestrator)
                messages = sim.messages
                live.durable_save(target / "TRAJECTORY.json", sim.model_dump(mode="json"))
                scored = sim.reward_info is not None and not meter.get("problem") and sim.termination_reason.value != "infrastructure_error"
                row.update(scored=scored, success=scored and is_successful(sim.reward_info.reward),
                           termination=meter.get("problem") or sim.termination_reason.value)
        calls = next_calls(messages, length)
        row.update(quota_reads=calls.count("get_data_usage"),
                   first_tools=next_calls(messages[:length + 1], length),
                   first_message=messages[length].content)
    except Exception as exc:
        row.update(termination=meter.get("problem") or f"{type(exc).__name__}: {exc}")
    finally:
        live.CURRENT.reset(token)
    row.update(calls=sum(r["calls"] for r in meter["roles"].values()),
               tokens=sum(r["tokens"] for r in meter["roles"].values()))
    live.durable_save(target / "RESULT.json", row)
    live.durable_save(target / "DECISIONS.json", stream.execution)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    logger.remove()
    carrier.register((PROFILE,))
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    if args.phase == "prepare":
        with patch("socket.socket.connect", side_effect=AssertionError("offline preflight")):
            prepare(tasks)
    else:
        run(tasks)
