"""A metered official dual-control pilot. Read the frozen cohort before running."""

from argparse import ArgumentParser
import hashlib
import json
import os
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

from audit_tau2_dialogue_frame import DATA, HERE, TAU2, read, sha
from run_attribution import load_config
from v28_rsi.additive_io import durable_save


ROOT = HERE / "studies/ceri_official_dev_preflight"
OUT = ROOT / "tau2_live_evolving_pilot"
DEV = ROOT / "TAU2_EVOLVING_DEV_COHORT.json"
MODEL = "deepseek/deepseek-flash"
BASE = "https://api.deepseek.com"
PROFILES = ("llm_agent", "ceri_dialogue_v4", "ceri_dialogue_contrast_off",
            "ceri_dialogue_planner_off", "ceri_dialogue_component_off")
STREAM_PROFILES = ("llm_agent", "ceri_dialogue_evolving", "ceri_dialogue_v4",
                   "ceri_dialogue_evolving_contrast_off", "ceri_dialogue_evolving_planner_off",
                   "ceri_dialogue_evolving_component_off")
CALLS_PER_ROLE = 20
TOKENS_PER_ROLE = 180_000
OUTPUT_CAP = 2048
MAX_STEPS = 48


def usage_total(response):
    usage = getattr(response, "usage", None)
    total = usage.get("total_tokens") if isinstance(usage, dict) else getattr(usage, "total_tokens", None)
    if type(total) is not int or total < 0:
        raise ValueError("Unknown response usage")
    return total


class DialogueMeter:
    def __init__(self, raw_completion, target):
        self.raw = raw_completion
        self.target = target
        self.role = ContextVar("ceri_dialogue_role", default=None)
        self.journal = []
        self.stopped = False
        self.totals = {name: {"calls": 0, "tokens": 0, "reserved": 0} for name in ("agent", "user")}

    def save(self):
        durable_save(self.target, {"stopped": self.stopped, "totals": self.totals, "receipts": self.journal})

    def __call__(self, **request):
        if self.stopped:
            raise RuntimeError("Unknown or over-budget response stopped this pilot")
        model = request.get("model")
        role = self.role.get()
        if role not in self.totals or model != MODEL:
            raise ValueError("Unexpected model call in Telecom development run")
        settings = {**request, "num_retries": 0, "max_tokens": OUTPUT_CAP, "timeout": 55, "temperature": 0}
        settings.update(api_base=BASE, extra_body={"thinking": {"type": "disabled"}})
        payload = json.dumps(settings, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        reserve = len(payload) + OUTPUT_CAP + 1024
        total = self.totals[role]
        if total["calls"] >= CALLS_PER_ROLE or total["tokens"] + total["reserved"] + reserve > TOKENS_PER_ROLE:
            raise RuntimeError(f"{role} development budget exhausted before dispatch")
        receipt = {"role": role, "model": model, "request_sha256": hashlib.sha256(payload).hexdigest(),
                   "status": "IN_FLIGHT", "reserved_tokens": reserve}
        self.journal.append(receipt)
        total["calls"] += 1
        total["reserved"] += reserve
        self.save()
        try:
            response = self.raw(**settings)
            tokens = usage_total(response)
        except Exception as exc:
            receipt.update(status="UNKNOWN", error=type(exc).__name__)
            self.stopped = True
            self.save()
            raise RuntimeError("Dialogue request outcome unknown; retries disabled") from None
        total["reserved"] -= reserve
        total["tokens"] += tokens
        receipt.update(status="COMPLETE", tokens=tokens, served_model=str(getattr(response, "model", "")))
        self.stopped = tokens > reserve or total["tokens"] > TOKENS_PER_ROLE
        self.save()
        return response

    def dispatch(self, role, generate):
        def wrapped(*args, **kwargs):
            token = self.role.set(role)
            try:
                return generate(*args, **kwargs)
            finally:
                self.role.reset(token)
        return wrapped


def prepare_official():
    """Freeze the official evaluation frame and the two-role model configuration."""
    from audit_tau2_dialogue_frame import initialization_fingerprint
    from tau2.config import DEFAULT_LLM_USER, DEFAULT_MAX_STEPS, DEFAULT_SEED
    from tau2.domains.telecom.environment import get_tasks

    task_path = DATA / "tasks.json"
    split_path = DATA / "split_tasks.json"
    ids = [task.id for task in get_tasks("base")]
    if len(ids) != 114 or len(set(ids)) != 114 or set(ids) != set(read(split_path)["base"]):
        raise ValueError("Expected the original Telecom base cohort")
    development = read(DEV)
    by_id = {row["id"]: row for row in read(task_path)}
    initial = {initialization_fingerprint(by_id[task_id]) for task_id in ids}
    if set(ids).intersection(row["task_id"] for row in development["tasks"]) or initial.intersection(
            row["initialization_fingerprint"] for row in development["tasks"]):
        raise ValueError("Development overlaps the official evaluation frame")
    target = ROOT / "TAU2_OFFICIAL_DIALOGUE_FRAME.json"
    durable_save(target, {"n": len(ids), "tasks": ids, "tasks_sha256": sha(task_path),
        "split_sha256": sha(split_path), "split": "base", "domain": "telecom", "arms": STREAM_PROFILES,
        "agent_model": MODEL, "user_model": MODEL, "endpoint": BASE, "thinking": False, "temperature": 0,
        "seed": DEFAULT_SEED, "upstream_max_steps": DEFAULT_MAX_STEPS, "upstream_default_user": DEFAULT_LLM_USER,
        "scorer": "tau2.runner.batch.run_single_task with official EvaluationType.ALL",
        "policy_scope": "V4 roaming/MMS port with independently validated cross-task updates; includes frozen v4 and three ablations",
        "budget_status": "Full evaluation budgets remain pending real development-dialogue accounting",
        "model_calls": 0})
    print(json.dumps({"official_telecom_tasks": len(ids), "arms": STREAM_PROFILES, "model_calls": 0}))


def prepare_learning_cohort():
    from audit_tau2_dialogue_frame import archive_ids, initialization_fingerprint
    from tau2.config import DEFAULT_SEED
    from tau2.domains.telecom.environment import get_tasks

    tasks = {row["id"]: row for row in read(DATA / "tasks.json")}
    _, previous = archive_ids(tasks)
    excluded = set(previous) | {task.id for task in get_tasks("base")}
    states = {initialization_fingerprint(tasks[task_id]) for task_id in excluded}
    groups = (("mms_roaming", 4), ("mms_control", 1), ("mobile_data_issue", 1), ("service_issue", 1))
    chosen = []
    for family, count in groups:
        ranked = sorted(tasks, key=lambda k: hashlib.sha256(("ceri-dialogue-v5/" + k).encode()).hexdigest())
        selected = []
        for task_id in ranked:
            name = family if not family.startswith("mms_") else "mms_issue"
            if task_id in excluded or not task_id.startswith(f"[{name}]"):
                continue
            targeted = "roaming_disabled_on" in task_id and "data_usage_exceeded" in task_id
            if family.startswith("mms_") and targeted != (family == "mms_roaming"):
                continue
            state = initialization_fingerprint(tasks[task_id])
            if state in states:
                continue
            states.add(state)
            selected.append({"task_id": task_id, "initialization_fingerprint": state, "family": family})
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError("Development fixture coverage changed")
        chosen.extend(selected)
    durable_save(DEV, {"agent_model": MODEL, "user_model": MODEL, "arms": STREAM_PROFILES,
        "seed": DEFAULT_SEED, "tasks": chosen, "scope": "Development selection by task family and initialization; no model calls"})
    print(json.dumps({"development_tasks": len(chosen), "model_calls": 0}))


def main():
    parser = ArgumentParser(description=__doc__)
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--prepare-official", action="store_true")
    offline.add_argument("--prepare-learning", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TAU2_DATA_DIR", str(TAU2 / "data"))
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if args.prepare_official or args.prepare_learning:
        with patch("socket.socket.connect", side_effect=AssertionError("Offline frame")), patch(
            "socket.socket.connect_ex", side_effect=AssertionError("Offline frame")
        ):
            (prepare_official if args.prepare_official else prepare_learning_cohort)()
        return
    load_config()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("The development pilot requires the project DeepSeek credential")
    if os.environ.get("DEEPSEEK_API_BASE", BASE).rstrip("/") != BASE or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") != "deepseek-flash":
        raise SystemExit("Expected the project DeepSeek endpoint and exact Flash model")
    from loguru import logger
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.runner.batch import run_single_task
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    from v28_rsi.tau2_dialogue import register
    from v28_rsi.tau2_dialogue_learning import SkillStream

    logger.remove()
    register()
    cohort_path = DEV
    cohort = read(cohort_path)
    if (cohort["agent_model"] != MODEL or cohort["user_model"] != MODEL or tuple(cohort["arms"]) != STREAM_PROFILES):
        raise ValueError("Development model or ablation frame changed")
    ids = [row["task_id"] for row in cohort["tasks"]]
    tasks = {row["id"]: row for row in read(DATA / "tasks.json") if row["id"] in ids}
    if set(tasks) != set(ids):
        raise ValueError("Development cohort mismatch")
    OUT.mkdir(exist_ok=False)
    durable_save(OUT / "PROTOCOL.json", {"cohort_sha256": sha(cohort_path), "tasks": ids, "arms": STREAM_PROFILES,
        "agent_model": MODEL, "user_model": MODEL, "user_simulator": "official prompt/tools with a DeepSeek backend",
        "seed": cohort["seed"], "max_steps": MAX_STEPS,
        "max_calls_per_role_per_case": CALLS_PER_ROLE, "max_tokens_per_role_per_case": TOKENS_PER_ROLE,
        "batch_max_calls": len(ids) * len(STREAM_PROFILES) * 2 * CALLS_PER_ROLE,
        "batch_max_tokens": len(ids) * len(STREAM_PROFILES) * 2 * TOKENS_PER_ROLE,
        "tasks_sha256": sha(DATA / "tasks.json"), "code_sha256": sha(Path(__file__)),
        "agent_code_sha256": sha(HERE / "v28_rsi/tau2_dialogue.py"),
        "learning_code_sha256": sha(HERE / "v28_rsi/tau2_dialogue_learning.py")})
    streams = {profile: SkillStream(frozen=profile in {"llm_agent", "ceri_dialogue_v4",
        "ceri_dialogue_evolving_planner_off", "ceri_dialogue_evolving_component_off"}) for profile in STREAM_PROFILES}
    rows = []
    for ordinal, task_id in enumerate(ids):
        for profile in STREAM_PROFILES:
            path = OUT / f"{ordinal}-{profile}"
            meter = DialogueMeter(llm_utils.completion, path / "API_LEDGER.json")
            config = TextRunConfig(domain="telecom", agent=profile, user="user_simulator", llm_agent=MODEL,
                llm_user=MODEL, llm_args_user={"temperature": 0}, max_steps=MAX_STEPS, seed=cohort["seed"])
            result = {"case": ordinal, "arm": profile, "reward": 0}
            stream = streams[profile]
            result["policy_before"] = stream.policy_hash
            try:
                with stream.dispatch(), patch.object(llm_utils, "completion", meter), patch.object(
                    llm_agent, "generate", meter.dispatch("agent", llm_agent.generate)
                ), patch.object(user_simulator, "generate", meter.dispatch("user", user_simulator.generate)):
                    simulation = run_single_task(config, Task.model_validate(tasks[task_id]), seed=cohort["seed"])
                result.update(reward=simulation.reward_info.reward if simulation.reward_info else 0,
                              steps=len(simulation.messages or []), termination=simulation.termination_reason.value)
                durable_save(path / "TRAJECTORY.json", simulation.model_dump(mode="json"))
                if not meter.stopped:
                    stream.observe(ordinal, simulation.messages or [])
            except Exception as exc:
                result["error"] = type(exc).__name__
            durable_save(path / "SKILL_STATE.json", stream.export())
            rows.append({**result, "usage": meter.totals, "policy_after": stream.policy_hash})
            durable_save(OUT / "RESULTS_PARTIAL.json", rows)
            if meter.stopped:
                return
    durable_save(OUT / "RESULTS.json", rows)


if __name__ == "__main__":
    main()
