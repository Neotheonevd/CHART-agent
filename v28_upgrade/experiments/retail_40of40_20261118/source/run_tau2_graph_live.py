"""Metered native Telecom benchmark for the CERI evidence-graph agent."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import mean, median
from threading import Lock
from time import perf_counter
from unittest.mock import patch

from audit_tau2_dialogue_frame import DATA, HERE, TAU2, initialization_fingerprint, read, sha
from run_tau2_dialogue_dev_pilot import BASE, MODEL, OUTPUT_CAP, usage_total
from v28_rsi.additive_io import durable_save

ROOT = HERE / "studies/tau2_graph_live_20261113"
FRAME = HERE / "studies/tau2_evidence_graph_official_smoke/TELECOM_114_PROTOCOL.json"
DEV = HERE / "studies/ceri_official_dev_preflight/TAU2_DEV_COHORT.json"
REGISTRY = HERE / "RESEARCH_SESSION_2026-11-05.json"
ARMS = ("llm_agent", "ceri_graph_a", "ceri_graph_ab", "ceri_graph_abc")
CALLS_PER_ROLE = 60
TOKENS_PER_ROLE = 1_200_000
CURRENT = ContextVar("telecom_meter", default=None)
ROLE = ContextVar("telecom_role", default=None)


def prepare():
    official, development = read(FRAME), read(DEV)
    for path, digest in official["pins"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Evaluation input changed: {path}")
    tasks = {x["id"]: x for x in read(DATA / "tasks.json")}
    official_ids = official["ordered_tasks"]
    official_states = {initialization_fingerprint(tasks[key]) for key in official_ids}
    dev = development["tasks"]
    if (len(official_ids) != len(set(official_ids)) or len(official_ids) != 114
            or any(x["task_id"] in official_ids or x["initialization_fingerprint"] in official_states
                   or initialization_fingerprint(tasks[x["task_id"]]) != x["initialization_fingerprint"] for x in dev)):
        raise ValueError("Development and full cohorts must have separate initial states")
    generator = Random(official["base_seed"])
    seeds = [generator.randint(0, 1_000_000) for _ in range(4)]
    ROOT.mkdir(exist_ok=False)
    pins = {**official["pins"], str(FRAME): sha(FRAME), str(DEV): sha(DEV), str(Path(__file__)): sha(Path(__file__))}
    durable_save(ROOT / "PROTOCOL.json", {
        "benchmark": "Telecom base, official text dual control and state evaluator",
        "arms": list(ARMS), "agent": MODEL, "user": MODEL, "endpoint": BASE,
        "development": [x["task_id"] for x in dev], "base": official_ids, "seeds": seeds,
        "same_task_order_per_arm": True, "within_trial_learning": "prior public dialogues and receipts only",
        "learning_resets": "start each arm and trial from the same empty experience",
        "max_steps": official["max_steps"], "max_output": OUTPUT_CAP,
        "calls_per_role_per_case": CALLS_PER_ROLE, "tokens_per_role_per_case": TOKENS_PER_ROLE,
        "retry": "no automatic provider or simulation retry",
        "four_trial_gate": "ABC must strictly improve on AB, A and the stock baseline in trial 1",
        "pins": pins,
    })


class Transport:
    def __init__(self, raw):
        self.raw = raw
        self.lock = Lock()
        self.unknown = set()
        self.streak = 0
        self.stopped = False
        # A previous interrupted dialogue cannot be replayed under the same body.
        for path in (HERE / "studies").glob("**/API_LEDGER.json"):
            for item in read(path).get("receipts", ()):
                if item["status"] in ("UNKNOWN", "IN_FLIGHT"):
                    self.unknown.add(item["request_sha256"])

    def __call__(self, **request):
        meter, role = CURRENT.get(), ROLE.get()
        if meter is None or role not in meter["roles"] or request.get("model") != MODEL:
            raise ValueError("Unmetered or unexpected model request")
        options = {**request, "num_retries": 0, "max_tokens": OUTPUT_CAP, "timeout": 55, "temperature": 0,
                   "api_base": BASE, "extra_body": {"thinking": {"type": "disabled"}}}
        payload = json.dumps(options, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        key = sha256(payload).hexdigest()
        reserve = len(payload) + OUTPUT_CAP + 1024
        stats = meter["roles"][role]
        with self.lock:
            if self.stopped or key in self.unknown:
                meter["problem"] = "transport_stopped" if self.stopped else "blocked_unknown_body"
                raise RuntimeError(meter["problem"])
        if meter.get("problem"):
            raise RuntimeError(meter["problem"])
        if stats["calls"] >= CALLS_PER_ROLE or stats["tokens"] + stats["reserved"] + reserve > TOKENS_PER_ROLE:
            meter["problem"] = "per_role_budget"
            raise RuntimeError(meter["problem"])
        record = {"role": role, "request_sha256": key, "status": "IN_FLIGHT", "reserved_tokens": reserve}
        meter["receipts"].append(record)
        stats["calls"] += 1
        stats["reserved"] += reserve
        self.save(meter)
        start = perf_counter()
        try:
            response = self.raw(**options)
            tokens = usage_total(response)
        except Exception as exc:
            record.update(status="UNKNOWN", error=type(exc).__name__, seconds=perf_counter() - start)
            meter["problem"] = "unknown_model_request"
            with self.lock:
                self.unknown.add(key)
                self.streak += 1
                self.stopped = self.stopped or self.streak >= 3 or getattr(exc, "status_code", None) in (401, 403)
            self.save(meter)
            raise RuntimeError(meter["problem"]) from None
        with self.lock:
            self.streak = 0
        stats["reserved"] -= reserve
        stats["tokens"] += tokens
        record.update(status="COMPLETE", tokens=tokens, seconds=perf_counter() - start)
        if stats["tokens"] > TOKENS_PER_ROLE:
            meter["problem"] = "per_role_budget"
        self.save(meter)
        return response

    @staticmethod
    def save(meter):
        durable_save(meter["path"], {"roles": meter["roles"], "receipts": meter["receipts"], "problem": meter.get("problem")})


def dispatch(role, generate):
    def wrapped(*args, **kwargs):
        token = ROLE.set(role)
        try:
            return generate(*args, **kwargs)
        finally:
            ROLE.reset(token)
    return wrapped


def summarize(rows, cases):
    reports = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        if not subset:
            continue
        reports[arm] = {
            "attempted": len(subset), "scheduled": cases, "official_reward": sum(x["scored"] for x in subset),
            "passed": sum(x["success"] for x in subset), "pass1": sum(x["success"] for x in subset) / cases,
            "mean_seconds": mean(x["seconds"] for x in subset), "median_seconds": median(x["seconds"] for x in subset),
            "calls": sum(x["calls"] for x in subset), "tokens": sum(x["tokens"] for x in subset),
            "unknown": sum(x["unknown"] for x in subset), "reserved": sum(x["reserved"] for x in subset),
            "terminations": dict(Counter(x["termination"] for x in subset)),
            "reader_used": sum(x["reader_used"] for x in subset),
            "planner_used": sum(x["planner_used"] for x in subset),
        }
    return reports


def execute_phase(name, ids, seed, tasks, protocol, transport):
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.metrics.agent_metrics import is_successful
    from tau2.runner.batch import run_single_task
    from v28_rsi.tau2_evidence_graph import RepairExperience, build_graph

    out = ROOT / name
    out.mkdir(exist_ok=False)
    start = perf_counter()
    live = []
    lock = Lock()
    streams = {arm: RepairExperience(arm) for arm in ARMS if arm != "llm_agent"}

    def run_arm(arm):
        stream = streams.get(arm)
        for index, task_id in enumerate(ids):
            folder = out / arm / f"{index:03d}"
            meter = {"path": folder / "API_LEDGER.json", "receipts": [],
                     "roles": {role: {"calls": 0, "tokens": 0, "reserved": 0} for role in ("agent", "user")}}
            info = {"arm": arm, "index": index, "task_id": task_id, "reward": 0, "success": False,
                    "scored": False, "termination": "unattempted", "reader_used": False, "planner_used": False}
            if transport.stopped:
                break
            stamp = perf_counter()
            config = TextRunConfig(domain="telecom", agent=arm, user="user_simulator", llm_agent=MODEL,
                                   llm_user=MODEL, llm_args_agent={"temperature": 0}, llm_args_user={"temperature": 0},
                                   max_steps=protocol["max_steps"], seed=seed)
            token = CURRENT.set(meter)
            exec_start = len(stream.execution) if stream else 0
            before_policy = stream.policy_hash if stream else None
            initial_route = stream.planner_route if stream else None
            try:
                with stream.dispatch() if stream else nullcontext():
                    sim = run_single_task(config, Task.model_validate(tasks[task_id]), seed=seed)
                durable_save(folder / "TRAJECTORY.json", sim.model_dump(mode="json"))
                info["termination"] = meter.get("problem") or sim.termination_reason.value
                if sim.reward_info is not None:
                    info.update(scored=True, reward=sim.reward_info.reward,
                                success=is_successful(sim.reward_info.reward) and not meter.get("problem")
                                and sim.termination_reason.value != "infrastructure_error")
                if stream and not meter.get("problem") and sim.termination_reason.value not in (
                        "infrastructure_error", "unexpected_error", "agent_error", "user_error"):
                    stream.observe(index, build_graph(sim.messages or []))
            except Exception as exc:
                info.update(termination=meter.get("problem") or type(exc).__name__)
            finally:
                CURRENT.reset(token)
            if stream:
                steps = stream.execution[exec_start:]
                info.update(policy_before=before_policy, policy_after=stream.policy_hash,
                            reader_used=any(x["decision"].startswith("learned_residual") for x in steps),
                            planner_used=initial_route == "device" and next(
                                (x["planned_probe"] for x in steps if x["planned_probe"]), None) == "device")
                durable_save(folder / "EXPERIENCE.json", {"steps": steps, "policy": stream.policy_hash,
                             "lineage": stream.lineage})
            info.update(seconds=perf_counter() - stamp, calls=sum(v["calls"] for v in meter["roles"].values()),
                        tokens=sum(v["tokens"] for v in meter["roles"].values()),
                        reserved=sum(v["reserved"] for v in meter["roles"].values()),
                        unknown=sum(x["status"] == "UNKNOWN" for x in meter["receipts"]))
            durable_save(folder / "RESULT.json", info)
            with lock:
                live.append(info)
                counts = dict(Counter(row["arm"] for row in live))
                durable_save(out / "PROGRESS.json", {"completed": counts, "scheduled_per_arm": len(ids),
                             "elapsed_seconds": perf_counter() - start,
                             "calls": sum(row["calls"] for row in live), "tokens": sum(row["tokens"] for row in live)})
                if index == 0 or (index + 1) % 5 == 0 or index + 1 == len(ids):
                    print(name, arm, index + 1, f"seconds={info['seconds']:.1f}", info["termination"], flush=True)

    with ThreadPoolExecutor(max_workers=len(ARMS)) as workers:
        list(workers.map(run_arm, ARMS))
    rows = sorted(live, key=lambda x: (x["index"], ARMS.index(x["arm"])))
    result = {"phase": name, "seed": seed, "n": len(ids), "wall_seconds": perf_counter() - start,
              "stopped": transport.stopped, "arms": summarize(rows, len(ids)), "rows": rows}
    durable_save(out / "LINEAGE.json", {arm: stream.export() for arm, stream in streams.items()})
    durable_save(out / "RESULTS.json", result)
    print(name, {arm: (r["passed"], r["attempted"], r["tokens"]) for arm, r in result["arms"].items()}, flush=True)
    return result


def score_repeated(results):
    from tau2.metrics.agent_metrics import pass_hat_k
    official = {}
    for arm in ARMS:
        trials = [{r["index"]: r["success"] for r in result["rows"] if r["arm"] == arm} for result in results]
        official[arm] = {f"pass^{k}": mean(pass_hat_k(len(trials), sum(t.get(i, False) for t in trials), k)
                         for i in range(results[0]["n"])) for k in range(1, len(trials) + 1)}
    return official


def execute(development_only=False):
    from loguru import logger
    from run_attribution import load_config
    from tau2.agent import llm_agent
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    from v28_rsi.tau2_evidence_graph import register

    protocol = read(ROOT / "PROTOCOL.json")
    for path, digest in protocol["pins"].items():
        if sha(Path(path)) != digest:
            raise RuntimeError(f"Frozen input changed: {path}")
    state = read(REGISTRY)
    if state.get("active_paid_run") or not state.get("no_active_paid_queue"):
        raise RuntimeError("Another paid evaluation is already registered")
    load_config()
    if (not os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") != "deepseek-flash"
            or os.environ.get("DEEPSEEK_API_BASE", BASE).rstrip("/") != BASE):
        raise RuntimeError("Missing matching official DeepSeek configuration")
    logger.remove()
    register()
    tasks = {x["id"]: x for x in read(DATA / "tasks.json")}
    transport = Transport(llm_utils.completion)
    marker = "DEVELOPMENT_STARTED.json" if development_only else "STARTED.json"
    with (ROOT / marker).open("x", encoding="utf-8") as receipt:
        json.dump({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()}, receipt)
    durable_save(REGISTRY, dict(state, active_paid_run=ROOT.name, no_active_paid_queue=False))
    try:
        with patch.object(llm_utils, "completion", transport), patch.object(
                llm_agent, "generate", dispatch("agent", llm_agent.generate)), patch.object(
                user_simulator, "generate", dispatch("user", user_simulator.generate)):
            pilot_path = ROOT / "development" / "RESULTS.json"
            pilot = read(pilot_path) if pilot_path.exists() else execute_phase(
                "development", protocol["development"], protocol["seeds"][0], tasks, protocol, transport)
            if development_only:
                return
            if transport.stopped or any(pilot["arms"].get(arm, {}).get("official_reward", 0) != pilot["n"] for arm in ARMS):
                print("Development protocol did not complete all official scores", flush=True)
                return
            first = execute_phase("trial1", protocol["base"], protocol["seeds"][0], tasks, protocol, transport)
            results = [first]
            complete = not transport.stopped and all(first["arms"].get(arm, {}).get("attempted") == first["n"] for arm in ARMS)
            score = {arm: data["passed"] for arm, data in first["arms"].items()}
            expand = complete and score["ceri_graph_abc"] > max(score[arm] for arm in ARMS[:-1])
            durable_save(ROOT / "RESULTS.json", {"complete_trial1": complete, "expand": expand,
                         "trials_completed": 1, "official_matched_metrics": score_repeated(results)})
            if expand:
                for index, seed in enumerate(protocol["seeds"][1:], 2):
                    result = execute_phase(f"trial{index}", protocol["base"], seed, tasks, protocol, transport)
                    if transport.stopped or any(result["arms"].get(arm, {}).get("attempted") != result["n"] for arm in ARMS):
                        break
                    results.append(result)
                    durable_save(ROOT / "RESULTS.json", {"complete_trial1": complete, "expand": expand,
                                 "trials_completed": len(results), "official_matched_metrics": score_repeated(results)})
    finally:
        current = read(REGISTRY)
        if current.get("active_paid_run") == ROOT.name:
            durable_save(REGISTRY, dict(current, active_paid_run=None, no_active_paid_queue=True))


if __name__ == "__main__":
    os.environ.setdefault("TAU2_DATA_DIR", str(TAU2 / "data"))
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "execute"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        execute(development_only=args.stage == "development")
