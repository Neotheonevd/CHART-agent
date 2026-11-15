"""Offline verification and a matched official Telecom dialogue pilot."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import run_tau2_graph_live as live


OUT = live.HERE / "studies/tau2_residual_dual_control_20261113"
FULL_OUT = live.HERE / "studies/tau2_stopping_base114_20261113"
WAVE4 = live.HERE / "studies/tau2_graph_base4_20261113"
WAVE8 = live.HERE / "studies/tau2_graph_base8_extension_20261113"
ARMS = live.ARMS[1:]


def offline():
    from loguru import logger
    from pydantic import TypeAdapter
    from tau2.data_model.message import Message, UserMessage
    from v28_rsi import tau2_dialogue_residual as repair

    logger.remove()
    adapter = TypeAdapter(list[Message])
    cases = []
    frozen_paths = []
    probes = []
    resolved_count = 0
    for path in (
        WAVE4 / "base_pilot/ceri_graph_ab/000/TRAJECTORY.json",
        WAVE8 / "base_pilot/ceri_graph_abc/001/TRAJECTORY.json",
        WAVE8 / "base_pilot/ceri_graph_abc/002/TRAJECTORY.json",
        WAVE8 / "base_pilot/ceri_graph_abc/003/TRAJECTORY.json",
    ):
        frozen_paths.append(path)
        messages = adapter.validate_python(live.read(path)["messages"])
        assert repair.build_graph(messages[:4]) is None
        for i, message in enumerate(messages):
            if not isinstance(message, UserMessage) or not message.content:
                continue
            graph = repair.build_graph(messages[:i + 1])
            if graph is None:
                continue
            action, _, event = repair.decide(graph, None, {"get_data_usage"})
            if graph.result == "resolved":
                assert action is None
                resolved_count += 1
                continue
            if not probes or probes[-1]["source"] != str(path):
                if action and action[0] == "quota":
                    probes.append({"source": str(path), "at": i, **event})
        cases.append({"source": str(path), "sha256": live.sha(path)})
    assert len(probes) >= 3 and resolved_count >= 1, (probes, resolved_count)

    # Exercise qualification and deployment with separated decision and validation
    # receipts. This fixture checks control flow, independently of the old logs.
    a, ab, abc = (repair.ResidualExperience(arm) for arm in ARMS)
    for i in range(3):
        for stream in (a, ab, abc):
            stream.observe(i, {"paired_phone": ((5, "ready"), (8, "ready")),
                              "paired_routes": ("other", (7, "available"), (9, "blocked"))})
    common = repair.Residual({"customer_id": "fixture", "line_id": "fixture"}, 3, "phone_changed",
                             4, "failed", (6, "available"), None, (5, "ready"), False, True)
    _, _, fixed = repair.decide(common, a, {"get_data_usage"})
    _, _, learned = repair.decide(common, ab, {"get_data_usage"})
    assert fixed["planned_probe"] == "phone" and learned["reader_used"] and learned["planned_probe"] is None
    common.incidental_phone = None
    common.quota = None
    common.attempted_quota = False
    _, _, fixed = repair.decide(common, ab, {"get_data_usage"})
    _, _, planned = repair.decide(common, abc, {"get_data_usage"})
    assert fixed["planned_probe"] == "quota" and planned["planned_probe"] == "phone" and planned["planner_used"]
    OUT.mkdir(exist_ok=True)
    live.durable_save(OUT / "OFFLINE.json", {"cases": cases, "new_quota_decisions": probes,
                     "resolved_prefixes_left_untouched": resolved_count, "model_calls": 0,
                     "control_flow_fixture": {"fixed": fixed, "reader": learned, "planner": planned},
                     "code_sha256": live.sha(Path(repair.__file__))})
    print("Offline passed", len(cases), len(probes), resolved_count, flush=True)


def prepare():
    source = live.read(WAVE8 / "PROTOCOL.json")
    previous = set(source["sample"] + source["previous_sample"] + source["development"])
    tasks = {r["id"]: r for r in live.read(live.DATA / "tasks.json")}
    used_states = {live.initialization_fingerprint(tasks[k]) for k in previous}
    picked = []
    salt = b"ceri-residual-dual-control-v1/"
    ordered = sorted(source["base"], key=lambda k: live.sha256(salt + k.encode()).digest())
    for family, limit in (("mms_issue", 10), ("mobile_data_issue", 1), ("service_issue", 1)):
        block = []
        for key in ordered:
            if key in previous or not key.startswith(f"[{family}]"):
                continue
            state = live.initialization_fingerprint(tasks[key])
            if state in used_states:
                continue
            used_states.add(state)
            block.append(key)
            if len(block) == limit:
                break
        if len(block) != limit:
            raise RuntimeError("Insufficient distinct held-out official tasks")
        picked.extend(block)
    sources = {**source["pins"], str(Path(__file__)): live.sha(Path(__file__))}
    repair = live.HERE / "v28_rsi/tau2_dialogue_residual.py"
    offline_path = OUT / "OFFLINE.json"
    if live.read(offline_path)["code_sha256"] != live.sha(repair):
        raise RuntimeError("Offline test must cover the frozen revision")
    sources.update({str(p): live.sha(p) for p in (repair, offline_path, WAVE8 / "PROTOCOL.json")})
    protocol = {**source, "arms": list(ARMS), "pins": sources, "sample": picked,
                "scope": "Official base, MMS-enriched pilot, one paired seed per task, no preloaded skill",
                "order": "fixed hash within family, MMS first to give cross-task feedback opportunities",
                "seed_policy": "same seed/order and empty experience, train only from earlier own dialogue prefixes",
                "paired_seed": source["seeds"][0],
                "batch_call_cap": len(picked) * len(ARMS) * 2 * live.CALLS_PER_ROLE,
                "batch_token_cap": len(picked) * len(ARMS) * 2 * live.TOKENS_PER_ROLE}
    with (OUT / "PROTOCOL.json").open("x", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)
    print("Frozen", len(picked), "tasks and", len(ARMS), "arms", flush=True)


def offline_full():
    from loguru import logger
    from pydantic import TypeAdapter
    from tau2.data_model.message import Message, UserMessage
    from v28_rsi import tau2_dialogue_stopping as repair

    logger.remove()
    adapter = TypeAdapter(list[Message])
    a, ab, abc = (repair.StoppingExperience(arm) for arm in ARMS)
    line = {"customer_id": "fixture", "line_id": "fixture"}
    quota = (8, "available")
    clear = repair.Evidence("data", line, 4, 5, "failed", quota, None, (5, "ready"), False, True)
    assert repair.choose(clear, abc, {"get_data_usage"})[0][0] == "message"
    validated = repair.Evidence("data", line, 4, 5, "failed", quota, (10, "ready"), (5, "ready"), True, True)
    for i in range(3):
        feedback = repair.collect_feedback([validated])
        for stream in (a, ab, abc):
            stream.observe(i, feedback)
    assert not a.stops and not ab.stops and abc.stops
    assert repair.choose(clear, ab, {"get_data_usage"})[0][0] == "message"
    assert repair.choose(clear, abc, {"get_data_usage"})[2]["planner_used"]
    conflict = repair.Evidence("data", line, 4, 5, "failed", quota, (10, "blocked"), (5, "ready"), True, True)
    abc.observe(3, repair.collect_feedback([conflict]))
    assert not abc.stops and abc.lineage[-1]["state"] == "reverted"
    wrong = OUT / "ceri_graph_abc/010/TRAJECTORY.json"
    good = OUT / "ceri_graph_ab/010/TRAJECTORY.json"
    messages = adapter.validate_python(live.read(wrong)["messages"])
    _, receipts = repair.actions_and_receipts(messages[:8])
    assert repair.verified_line(messages[:8], receipts) is None
    ids = repair.line_lookup(messages[:8], receipts, {"get_details_by_id"})
    assert ids and "L1001" not in ids and "L1002" in ids
    bad_call = repair.tool_response(("get_data_usage", {"customer_id": "C1001", "line_id": "L1001"}))
    assert repair.wrong_line_calls(bad_call, {"customer_id": "C1001", "line_id": "L1002"}) == ["get_data_usage"]
    sources = [good, WAVE8 / "base_pilot/ceri_graph_abc/002/TRAJECTORY.json",
               WAVE8 / "base_pilot/ceri_graph_abc/003/TRAJECTORY.json"]
    observations = []
    for file in sources:
        messages = adapter.validate_python(live.read(file)["messages"])
        goal = repair.requested_goal(messages)
        actions = []
        for i, msg in enumerate(messages):
            if not isinstance(msg, UserMessage):
                continue
            prefix = messages[:i + 1]
            _, receipts = repair.actions_and_receipts(prefix)
            graph = repair.graph_for(prefix, receipts, repair.verified_line(prefix, receipts), goal)
            action, _, event = repair.choose(graph, a, {"get_data_usage"})
            if action:
                actions.append({"turn": i, "probe": action[0]})
        assert actions, str(file)
        observations.append({"source": str(file), "sha256": live.sha(file), "goal": goal, "actions": actions})
    FULL_OUT.mkdir(exist_ok=True)
    live.durable_save(FULL_OUT / "OFFLINE.json", {"model_calls": 0, "old_trajectories": observations,
                      "line_lookup": list(ids), "wrong_line_blocked": True, "planner_fixture": abc.lineage,
                      "code_sha256": live.sha(Path(repair.__file__))})
    print("Offline: old trajectories, line grounding, planner activation and reversal passed", flush=True)


def prepare_full():
    from tau2.domains.telecom.environment import get_tasks

    source = live.read(WAVE8 / "PROTOCOL.json")
    actual = [task.id for task in get_tasks("base")]
    declared = live.read(live.DATA / "split_tasks.json")["base"]
    if len(actual) != 114 or len(set(actual)) != 114 or set(actual) != set(declared) or set(actual) != set(source["base"]):
        raise RuntimeError("Official Telecom base must match the frozen 114 tasks")
    from v28_rsi import tau2_dialogue_stopping as repair
    offline_path = FULL_OUT / "OFFLINE.json"
    if live.read(offline_path)["code_sha256"] != live.sha(Path(repair.__file__)):
        raise RuntimeError("Offline test must cover the frozen revision")
    pins = dict(source["pins"])
    for file in (Path(__file__), Path(repair.__file__), live.HERE / "v28_rsi/tau2_dialogue_residual.py",
                 offline_path, WAVE8 / "PROTOCOL.json"):
        pins[str(file)] = live.sha(file)
    sample = sorted(actual, key=lambda k: live.sha256(b"ceri-stopping-base114-v1/" + k.encode()).digest())
    protocol = {**source, "arms": list(live.ARMS), "pins": pins, "sample": sample,
                "scope": "Original official Telecom text base; one dual-control trial per task and arm",
                "order": "same frozen hash ordering for each arm",
                "seed_policy": "all arms start empty; only prior own public dialogue trains each enabled layer",
                "paired_seed": source["seeds"][0],
                "batch_call_cap": len(sample) * len(live.ARMS) * 2 * live.CALLS_PER_ROLE,
                "batch_token_cap": len(sample) * len(live.ARMS) * 2 * live.TOKENS_PER_ROLE,
                "ablations": {"llm_agent": "stock baseline", "ceri_graph_a": "verified line and evidence graph",
                              "ceri_graph_ab": "A plus learned reader normalization",
                              "ceri_graph_abc": "AB plus learned evidence stopping"}}
    with (FULL_OUT / "PROTOCOL.json").open("x", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)
    print("Frozen full official Telecom cohort:", len(sample), "tasks,", len(live.ARMS), "arms", flush=True)


NO_FEEDBACK = {"infrastructure_error", "unexpected_error", "agent_error", "user_error"}


def read_case_checkpoints(out, protocol):
    """Recover the contiguous per-arm records without resending paid requests."""
    checkpoints = {}
    for arm in protocol["arms"]:
        rows = []
        previous_policy = None
        for index, task_id in enumerate(protocol["sample"]):
            folder = out / arm / f"{index:03d}"
            result = folder / "RESULT.json"
            ledger = folder / "API_LEDGER.json"
            if result.is_file():
                row = live.read(result)
                if (row["arm"], row["index"], row["task_id"]) != (arm, index, task_id):
                    raise RuntimeError(f"Case identity does not match protocol: {folder}")
                previous_policy = row["policy_after"]
                rows.append(row)
                continue
            if not ledger.is_file():
                break
            # The dialogue never published a score. Preserve the original
            # ledger, including any in-flight reservations, as the evidence.
            recorded = live.read(ledger)
            receipts = recorded["receipts"]
            if not receipts:
                break
            if index == 0 and arm != "llm_agent":
                from v28_rsi.tau2_dialogue_stopping import StoppingExperience
                previous_policy = StoppingExperience(arm).policy_hash
            row = {"arm": arm, "index": index, "task_id": task_id, "reward": 0, "success": False,
                   "scored": False, "policy_before": previous_policy, "policy_after": previous_policy,
                   "termination": "interrupted_dialogue", "reader_used": False, "planner_used": False,
                   "probe_actions": {}, "residual_entered": False,
                   "seconds": sum(x.get("seconds", 0) for x in receipts),
                   "calls": len(receipts), "tokens": sum(x.get("tokens", 0) for x in receipts),
                   "unknown": sum(x["status"] in ("IN_FLIGHT", "UNKNOWN") for x in receipts),
                   "reserved": sum(x.get("reserved_tokens", 0) for x in receipts
                                   if x["status"] in ("IN_FLIGHT", "UNKNOWN"))}
            rows.append(row)
        if any(int(f.parent.name) >= len(rows) for f in (out / arm).glob("*/RESULT.json")):
            raise RuntimeError(f"Noncontiguous scored checkpoints for {arm}")
        checkpoints[arm] = rows
    return checkpoints


def execute(full=False, resume=False, *, destination=None, revision=None):
    from loguru import logger
    from run_attribution import load_config
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.metrics.agent_metrics import is_successful
    from tau2.runner.batch import run_single_task
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    if revision is not None:
        repair = revision
    elif full:
        from v28_rsi import tau2_dialogue_stopping as repair
    else:
        from v28_rsi import tau2_dialogue_residual as repair

    out = destination or (FULL_OUT if full else OUT)
    arms = live.ARMS if full else ARMS
    protocol = live.read(out / "PROTOCOL.json")
    if tuple(protocol["arms"]) != arms:
        raise RuntimeError("Frozen arm roster changed")
    for path, sha in protocol["pins"].items():
        if resume and destination is None and Path(path).resolve() == Path(__file__).resolve():
            path = out / "FROZEN_RUNNER.py"
        if live.sha(Path(path)) != sha:
            raise RuntimeError(f"Frozen source changed: {path}")
    registry = live.read(live.REGISTRY)
    if registry.get("active_paid_run") or not registry.get("no_active_paid_queue"):
        raise RuntimeError("Another paid experiment is already registered")
    load_config()
    if (not os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("DEEPSEEK_API_BASE", live.BASE).rstrip("/") != live.BASE
            or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") != "deepseek-flash"):
        raise RuntimeError("Expected configured official DeepSeek API")
    logger.remove()
    repair.register(ARMS)
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    prior = live.read(out / "RESULTS.json") if resume and (out / "RESULTS.json").exists() else None
    initial = read_case_checkpoints(out, protocol) if resume else {}
    if resume and all(len(rows) == len(protocol["sample"]) for rows in initial.values()):
        raise RuntimeError("All cases are already accounted for")
    raw_completion = llm_utils.completion
    # Keep the original request hash and benchmark arguments. Disable the
    # provider SDK retry separately from the LiteLLM retry setting.
    def no_sdk_retry(**kwargs):
        return raw_completion(**kwargs, max_retries=0)

    transport = live.Transport(no_sdk_retry if resume or revision is not None else raw_completion)
    seed = protocol["paired_seed"]
    start = perf_counter()

    def run_arm(arm):
        stream = None
        if arm != "llm_agent":
            stream = (repair.PlannerExperience(arm) if revision is not None else
                      repair.StoppingExperience(arm) if full else repair.ResidualExperience(arm))
        rows = initial.get(arm, [])
        for index, row in enumerate(rows):
            if row["index"] != index or row["task_id"] != protocol["sample"][index]:
                raise RuntimeError("Stopped results do not match the frozen task order")
            checkpoint_path = out / arm / f"{index:03d}" / "EXPERIENCE.json"
            if stream and checkpoint_path.is_file() and row["termination"] not in (
                    "interrupted_dialogue", "unknown_model_request", "blocked_unknown_body",
                    "transport_stopped", "per_role_budget"):
                checkpoint = live.read(checkpoint_path)
                if row["termination"] not in NO_FEEDBACK and not row.get("error"):
                    stream.observe(index, checkpoint["feedback"])
                stream.execution.extend(checkpoint["steps"])
            if stream and stream.policy_hash != row["policy_after"]:
                raise RuntimeError("Cannot reproduce the stopped policy from its evidence")
        for index in range(len(rows), len(protocol["sample"])):
            task_id = protocol["sample"][index]
            if transport.stopped:
                break
            folder = out / arm / f"{index:03d}"
            if (folder / "API_LEDGER.json").exists() or (folder / "RESULT.json").exists():
                raise RuntimeError(f"Refusing to overwrite existing case receipts: {folder}")
            meter = {"path": folder / "API_LEDGER.json", "receipts": [],
                     "roles": {role: {"calls": 0, "tokens": 0, "reserved": 0} for role in ("agent", "user")}}
            cfg = TextRunConfig(domain="telecom", agent=arm, user="user_simulator", llm_agent=live.MODEL,
                                llm_user=live.MODEL, llm_args_agent={"temperature": 0},
                                llm_args_user={"temperature": 0}, max_steps=protocol["max_steps"], seed=seed)
            info = {"arm": arm, "index": index, "task_id": task_id, "reward": 0, "success": False,
                    "scored": False, "policy_before": stream.policy_hash if stream else None}
            stamp = perf_counter()
            before = len(stream.execution) if stream else 0
            if stream:
                stream.current_graphs.clear()
            token = live.CURRENT.set(meter)
            try:
                with stream.dispatch() if stream else nullcontext():
                    sim = run_single_task(cfg, Task.model_validate(tasks[task_id]), seed=seed)
                live.durable_save(folder / "TRAJECTORY.json", sim.model_dump(mode="json"))
                info["termination"] = meter.get("problem") or sim.termination_reason.value
                if sim.reward_info is not None:
                    reward = sim.reward_info.reward
                    info.update(scored=True, reward=reward, success=is_successful(reward) and not meter.get("problem")
                                and sim.termination_reason.value != "infrastructure_error")
                if stream and not meter.get("problem") and sim.termination_reason.value not in NO_FEEDBACK:
                    stream.observe(index, repair.collect_feedback(stream.current_graphs))
            except Exception as exc:
                info["termination"] = meter.get("problem") or type(exc).__name__
                info["error"] = type(exc).__name__
                if not meter.get("problem"):
                    info["success"] = False
            finally:
                live.CURRENT.reset(token)
            steps = stream.execution[before:] if stream else []
            probes = Counter(step["planned_probe"] for step in steps if step.get("planned_probe"))
            info.update(policy_after=stream.policy_hash if stream else None, reader_used=any(x.get("reader_used") for x in steps),
                        planner_used=any(x.get("planner_used") for x in steps), probe_actions=dict(probes),
                        residual_entered=any(x.get("result") == "failed" for x in steps), seconds=perf_counter()-stamp,
                        calls=sum(r["calls"] for r in meter["roles"].values()),
                        tokens=sum(r["tokens"] for r in meter["roles"].values()),
                        unknown=sum(r["status"] == "UNKNOWN" for r in meter["receipts"]),
                        reserved=sum(r["reserved"] for r in meter["roles"].values()))
            if stream:
                live.durable_save(folder / "EXPERIENCE.json", {"steps": steps, "lineage": stream.lineage,
                                  "feedback": repair.collect_feedback(stream.current_graphs)})
            live.durable_save(folder / "RESULT.json", info)
            rows.append(info)
            if index == 0 or (index + 1) % 5 == 0 or not info["scored"] or index + 1 == len(protocol["sample"]):
                print(arm, index+1, info["termination"], int(info["success"]), flush=True)
        return rows, stream.export() if stream else None

    marker_name = "STARTED.json"
    if resume:
        sequence = 1 + sum(1 for _ in out.glob("RESUMED*.json"))
        marker_name = f"RESUMED_{sequence:03d}.json"
        for arm, rows in initial.items():
            for row in rows:
                result = out / arm / f"{row['index']:03d}" / "RESULT.json"
                if not result.exists():
                    live.durable_save(result, row)
        for name in ("RESULTS.json", "LINEAGE.json"):
            if (out / name).is_file():
                archived = out / f"STOPPED_{sequence:03d}_{name}"
                with archived.open("xb") as saved:
                    saved.write((out / name).read_bytes())
    with (out / marker_name).open("x", encoding="utf-8") as marker:
        details = {"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()}
        if resume:
            details.update(failed_requests_preserved=sum(row["unknown"] for rows in initial.values() for row in rows),
                           checkpoints={arm: len(rows) for arm, rows in initial.items()}, sdk_retries=0,
                           runner_sha256=live.sha(Path(__file__)))
        json.dump(details, marker)
    live.durable_save(live.REGISTRY, dict(registry, active_paid_run=out.name, no_active_paid_queue=False))
    try:
        with patch.object(llm_utils, "completion", transport), patch.object(
            llm_agent, "generate", live.dispatch("agent", llm_agent.generate)
        ), patch.object(user_simulator, "generate", live.dispatch("user", user_simulator.generate)):
            with ThreadPoolExecutor(max_workers=len(arms)) as workers:
                reports = list(workers.map(run_arm, arms))
        rows = [row for branch, _ in reports for row in branch]
        reports_by_arm = live.summarize(rows, len(protocol["sample"]))
        for arm, summary in reports_by_arm.items():
            subset = [r for r in rows if r["arm"] == arm]
            summary["residual_entered"] = sum(r["residual_entered"] for r in subset)
            summary["probe_actions"] = dict(sum((Counter(r["probe_actions"]) for r in subset), Counter()))
        live.durable_save(out / "LINEAGE.json", {arm: r[1] for arm, r in zip(arms, reports, strict=True)})
        live.durable_save(out / "RESULTS.json", {"n": len(protocol["sample"]), "seed": seed,
                          "wall_seconds": perf_counter()-start, "prior_report_wall_seconds": prior["wall_seconds"] if prior else 0,
                          "stopped": transport.stopped,
                          "arms": reports_by_arm, "rows": rows})
    finally:
        latest = live.read(live.REGISTRY)
        if latest.get("active_paid_run") == out.name:
            live.durable_save(live.REGISTRY, dict(latest, active_paid_run=None, no_active_paid_queue=True))


if __name__ == "__main__":
    os.environ.setdefault("TAU2_DATA_DIR", str(live.TAU2 / "data"))
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "prepare", "execute", "offline-full", "prepare-full",
                                         "execute-full", "resume-full"))
    stage = parser.parse_args().stage
    if stage == "offline":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline test")), patch(
                "socket.socket.connect_ex", side_effect=AssertionError("Offline test")):
            offline()
    elif stage == "offline-full":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline test")), patch(
                "socket.socket.connect_ex", side_effect=AssertionError("Offline test")):
            offline_full()
    elif stage == "prepare-full":
        with patch("socket.socket.connect", side_effect=AssertionError("Offline cohort freeze")), patch(
                "socket.socket.connect_ex", side_effect=AssertionError("Offline cohort freeze")):
            prepare_full()
    elif stage == "prepare":
        prepare()
    else:
        execute(full=stage in ("execute-full", "resume-full"), resume=stage == "resume-full")
