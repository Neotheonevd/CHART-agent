"""Paired real-API continuations from identical native Telecom checkpoints."""

import argparse
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from pydantic import TypeAdapter
from tau2.data_model.message import AssistantMessage, Message, UserMessage
from tau2.data_model.simulation import TextRunConfig
from tau2.data_model.tasks import InitialState, Task
from tau2.runner.build import build_orchestrator
from tau2.runner.simulation import run_simulation
from tau2.metrics.agent_metrics import is_successful
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.agent import llm_agent
from tau2.user import user_simulator
from tau2.utils import llm_utils

import run_tau2_graph_live as live
from run_attribution import load_config
from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import MMS
from v28_rsi.tau2_dialogue_planner_feedback import visible_messages, tool_response
from v28_rsi.tau2_dialogue_recovery_actor import RecoveryAgent, register
from v28_rsi.tau2_directional_learning import PlannerExperience, final_feedback, learned_check


STUDIES = live.HERE / "studies"
SOURCE = STUDIES / "tau2_directional_recovery_20261115"
SELECTED = STUDIES / "tau2_diagnostic_feedback_audit_20261115/RESULTS.json"
OUT = STUDIES / "tau2_diagnostic_checkpoint13_20261115"
ADAPTER = TypeAdapter(list[Message])
ARMS = ("fixed", "learned")
PROFILE = "ceri_graph_ab"
FIRST = ContextVar("checkpoint_first_action", default=None)
EXPECTED_START = ContextVar("checkpoint_start_hashes", default=None)


def original_path(case):
    return SOURCE / "ceri_graph_abc" / f"{case-1:03d}" / "TRAJECTORY.json"


def archived(case):
    return ADAPTER.validate_python(live.read(original_path(case))["messages"])


def config(seed, steps):
    return TextRunConfig(domain="telecom", agent=PROFILE, user="user_simulator",
                         llm_agent=live.MODEL, llm_user=live.MODEL,
                         llm_args_agent={"temperature": 0}, llm_args_user={"temperature": 0},
                         seed=seed, max_steps=steps)


def start_task(tasks, selection):
    task = Task.model_validate(tasks[selection["task_id"]])
    initial = task.initial_state or InitialState()
    history = archived(selection["case"])[:selection["full_prefix_length"]]
    if digest(ADAPTER.dump_python(history, mode="json")) != selection["history_hash"]:
        raise RuntimeError("Archived checkpoint changed")
    return task.model_copy(update={"initial_state": initial.model_copy(update={"message_history": history})})


def start_hash(orchestrator):
    env = orchestrator.environment
    return {"account": env.get_db_hash(), "device": env.get_user_db_hash()}


def prepare():
    if (OUT / "STARTED.json").exists():
        raise RuntimeError("The experiment already started")
    source = live.read(SOURCE / "PROTOCOL.json")
    picks = [row for row in live.read(SELECTED)["later_actions"] if row["changed"] and row["route"] == "reuse_quota"]
    assert len(picks) == len({row["case"] for row in picks}) == 13
    stream = PlannerExperience("ceri_graph_abc")
    witnesses = sorted({case for row in picks for case in row["learning_source_cases"]})
    assert max(witnesses) < min(row["case"] for row in picks)
    for i in witnesses:
        stream.observe(i-1, final_feedback(archived(i)))
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    register((PROFILE,))
    selections = []
    for item in picks:
        case, turn = item["case"], item["turn"]
        full = archived(case)
        public = visible_messages(full)
        next_message = public[turn]
        full_index = next(i for i, message in enumerate(full) if message is next_message)
        history = full[:full_index]
        assert isinstance(history[-1], UserMessage) and MMS.search(history[-1].content or "")
        assert next_message.tool_calls and len(next_message.tool_calls) == 1
        call = next_message.tool_calls[0]
        assert call.name == "get_data_usage"
        route, response, _, _ = learned_check(public[:turn], stream, {call.name})
        assert route == "reuse_quota" and response.content and not response.tool_calls
        row = {"case": case, "task_id": source["sample"][case-1], "full_prefix_length": len(history),
               "history_hash": digest(ADAPTER.dump_python(history, mode="json")),
               "fixed_tools": [[call.name, call.arguments]], "learned_question": response.content}
        task = start_task(tasks, row)
        hashes = []
        for arm in ARMS:
            native = build_orchestrator(config(source["paired_seed"], source["max_steps"]), task.model_copy(deep=True))
            native.initialize()  # Official strict replay of both participants' tool calls.
            assert not native.done and native.message.content == history[-1].content
            hashes.append(start_hash(native))
        assert hashes[0] == hashes[1] and all(hashes[0].values())
        row["state_hashes"] = hashes[0]
        selections.append(row)
    source_files = [Path(__file__), Path(live.__file__), SELECTED, SOURCE / "PROTOCOL.json",
                    live.DATA / "tasks.json", *(original_path(row["case"]) for row in selections),
                    *(original_path(i) for i in witnesses)]
    source_files.extend(live.HERE / "v28_rsi" / name for name in (
        "tau2_directional_learning.py", "tau2_dialogue_recovery_actor.py",
        "tau2_dialogue_planner_feedback.py", "tau2_pre_escalation_check.py",
        "tau2_dialogue_stopping.py",
    ))
    protocol = {"cases": selections, "arms": ARMS, "training_cases": witnesses, "model": live.MODEL,
                "paired_seed": source["paired_seed"], "max_steps": source["max_steps"],
                "calls_per_role_per_case": live.CALLS_PER_ROLE,
                "tokens_per_role_per_case": live.TOKENS_PER_ROLE,
                "batch_call_cap": 26 * 2 * live.CALLS_PER_ROLE,
                "batch_token_cap": 26 * 2 * live.TOKENS_PER_ROLE,
                "full_run_gate": "Positive net paired success delta on this development set; verify separately on all 114.",
                "pins": {str(path.resolve()): live.sha(path) for path in source_files}}
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print("Strict native replay passed", len(selections), "pairs", flush=True)


def run():
    protocol = live.read(OUT / "PROTOCOL.json")
    if any(live.sha(Path(path)) != expected for path, expected in protocol["pins"].items()):
        raise RuntimeError("Frozen protocol inputs changed")
    registry = live.read(live.REGISTRY)
    if registry.get("active_paid_run") or not registry.get("no_active_paid_queue"):
        raise RuntimeError("Existing API batch still has the queue")
    load_config()
    if (not os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("DEEPSEEK_API_BASE", live.BASE).rstrip("/") != live.BASE
            or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") != "deepseek-flash"):
        raise RuntimeError("Configured DeepSeek API does not match the frozen run")
    register((PROFILE,))
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    original_completion = llm_utils.completion
    transport = live.Transport(lambda **kwargs: original_completion(**kwargs, max_retries=0))
    with (OUT / "STARTED.json").open("x", encoding="utf-8") as marker:
        json.dump({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()}, marker)
    live.durable_save(live.REGISTRY, dict(registry, active_paid_run=OUT.name, no_active_paid_queue=False))
    original_next = RecoveryAgent.generate_next_message
    original_initialize = Orchestrator.initialize

    def initialize_from_checkpoint(self):
        original_initialize(self)
        if start_hash(self) != EXPECTED_START.get():
            raise RuntimeError("Live branch did not restore the frozen environment state")

    def continue_from_action(self, message, state):
        first = FIRST.get()
        if first is None:
            return original_next(self, message, state)
        FIRST.set(None)
        response = tool_response(*first) if isinstance(first, list) else AssistantMessage(
            role="assistant", content=first)
        state.messages.extend((message, response))
        return response, state

    def one(selection, arm):
        folder = OUT / f"{selection['case']:03d}" / arm
        meter = {"path": folder / "API_LEDGER.json", "receipts": [],
                 "roles": {role: {"calls": 0, "tokens": 0, "reserved": 0} for role in ("user", "agent")}}
        task = start_task(tasks, selection)
        cfg = config(protocol["paired_seed"], protocol["max_steps"])
        stream = PlannerExperience(PROFILE)
        checkpoint = live.CURRENT.set(meter)
        expected = EXPECTED_START.set(selection["state_hashes"])
        action = FIRST.set(selection["fixed_tools"] if arm == "fixed" else selection["learned_question"])
        row = {"case": selection["case"], "arm": arm, "scored": False, "success": False}
        try:
            with stream.dispatch():
                sim = run_simulation(build_orchestrator(cfg, task, seed=protocol["paired_seed"]))
            live.durable_save(folder / "TRAJECTORY.json", sim.model_dump(mode="json"))
            usable = sim.reward_info is not None and not meter.get("problem") and sim.termination_reason.value != "infrastructure_error"
            suffix = sim.messages[selection["full_prefix_length"]:]
            row.update(scored=usable, success=usable and is_successful(sim.reward_info.reward),
                       termination=meter.get("problem") or sim.termination_reason.value,
                       quota_reads=sum(c.name == "get_data_usage" for m in suffix
                                       for c in getattr(m, "tool_calls", None) or ()),
                       next_action_applied=FIRST.get() is None)
        except Exception as exc:
            row.update(termination=meter.get("problem") or type(exc).__name__)
        finally:
            FIRST.reset(action)
            EXPECTED_START.reset(expected)
            live.CURRENT.reset(checkpoint)
        row.update(calls=sum(m["calls"] for m in meter["roles"].values()),
                   tokens=sum(m["tokens"] for m in meter["roles"].values()))
        live.durable_save(folder / "RESULT.json", row)
        print(row, flush=True)
        return row

    def pair(selection):
        # Alternate arm order across case pairs.
        arms = ARMS if selection["case"] % 2 else reversed(ARMS)
        return {arm: one(selection, arm) for arm in arms}

    try:
        with (
            patch.object(RecoveryAgent, "generate_next_message", continue_from_action),
            patch.object(Orchestrator, "initialize", initialize_from_checkpoint),
            patch.object(llm_utils, "completion", transport),
            patch.object(llm_agent, "generate", live.dispatch("agent", llm_agent.generate)),
            patch.object(user_simulator, "generate", live.dispatch("user", user_simulator.generate)),
            ThreadPoolExecutor(max_workers=3) as workers,
        ):
            pairs = list(workers.map(pair, protocol["cases"]))
        scored = [p for p in pairs if all(p[a]["scored"] for a in ARMS)]
        wins = [p["learned"]["case"] for p in scored if p["learned"]["success"] and not p["fixed"]["success"]]
        losses = [p["fixed"]["case"] for p in scored if p["fixed"]["success"] and not p["learned"]["success"]]
        live.durable_save(OUT / "RESULTS.json", {"pairs": pairs, "n_paired_scored": len(scored),
                           "success": {a: sum(p[a]["success"] for p in scored) for a in ARMS},
                           "quota_reads": {a: sum(p[a]["quota_reads"] for p in scored) for a in ARMS},
                           "gains": wins, "losses": losses, "net": len(wins)-len(losses)})
    finally:
        state = live.read(live.REGISTRY)
        if state.get("active_paid_run") == OUT.name:
            live.durable_save(live.REGISTRY, dict(state, active_paid_run=None, no_active_paid_queue=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.phase == "prepare":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline preflight")):
            prepare()
    else:
        run()
