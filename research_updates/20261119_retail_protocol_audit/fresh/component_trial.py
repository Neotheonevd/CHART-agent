"""Compare single rule removals on all 40 verification conversations, sharing only exact request prefixes."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_pair as run
from audit_retail import trace_events, visible


DEST = Path(os.environ.get("COREX_RETAIL_COMPONENTS", run.ROOT/"runs/tau2_retail_component_ablation_20261119_01"))
DESIGN = Path(__file__).with_name("component_protocol.json")
COMPONENTS = tuple(run.read(DESIGN)["components"])


def protocol():
    settings = run.verify()
    plan = dict(design=run.read(DESIGN), design_sha256=run.sha(DESIGN), program=run.sha(Path(__file__)),
                cohort=run.sha(run.OUT/"PROTOCOL.json"), observer=run.sha(run.HERE/"run_pair.py"),
                replay=run.sha(run.HERE/"audit_retail.py"), tasks=settings["sample"], roles=settings["role_caps"],
                role_tokens=settings["role_token_cap"], batch_tokens=settings["batch_tokens_per_arm"],
                batch_calls=settings["batch_calls_per_arm"], price_guard_usd=settings["peak_price_guard_usd_per_arm"])
    return plan, settings


def remove(component):
    from v28_rsi import retail_decision_boundaries_v2 as decisions
    from v28_rsi import retail_local_repair as local
    from v28_rsi import retail_verification_repair as identity
    if component == "moving_zip":
        return patch.object(identity, "verification_dispute", return_value=None)
    if component == "write_preconditions":
        return patch.object(local, "repair_conflicts", return_value=[])
    condition = {"write_priority": "first_write_blocks_alternative",
                 "cancel_motive": "confirm_stated_cancellation_motive"}[component]
    original = decisions.decision_question

    def suppress(*args, **kwargs):
        decision = original(*args, **kwargs)
        return None if decision and decision["condition"] == condition else decision
    return patch.object(decisions, "decision_question", suppress)


class ReplySource:
    def __init__(self, folder, reference, live, provider, replay):
        self.folder = folder
        self.reference = reference
        self.live = live
        self.provider = provider
        self.replay = replay
        self.log = []
        self.first_difference = None
        self.original = run.read(reference / "API_LEDGER.json")["receipts"]

    def __call__(self, **options):
        import litellm
        ordinal = len(self.log)
        role = self.live.ROLE.get()
        receipt = self.live.CURRENT.get()["receipts"][-1]
        request_sha = sha256(json.dumps(options, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
        assert receipt["request_sha256"] == request_sha and receipt["role"] == role and receipt["status"] == "IN_FLIGHT"
        prior = self.original[ordinal] if ordinal < len(self.original) else {}
        if (self.first_difference is None and
                (prior.get("request_sha256"), prior.get("role")) != (request_sha, role)):
            self.first_difference = dict(ordinal=ordinal, role=role, request=request_sha,
                                         reference_role=prior.get("role"), reference_request=prior.get("request_sha256"))
        shared = self.first_difference is None
        relative = Path("sdk") / f"{ordinal+1:03d}"
        slot = (self.reference if shared else self.folder) / relative
        if shared or self.replay:
            stored = run.read(slot/"request.json")
            assert (stored["request_sha256"],stored["role"]) == (request_sha,role)
            assert all(options[k] == v for k,v in stored["provider_fields"].items())
            result = litellm.ModelResponse(**run.read(slot/"response.json"))
        else:
            # The already registered outer transport owns admission, exposure and timeouts.
            # Keep the SDK's own retry disabled as in the frozen Retail runner.
            result = run.observe(self.provider, self.live)(**options, max_retries=0)
        entry = dict(ordinal=ordinal, role=role, shared=shared, request=request_sha,
                     response=run.sha(slot/"response.json"), id_sha256=sha256(result.id.encode()).hexdigest(),
                     tokens=result.usage.total_tokens)
        assert result.model == "deepseek-flash"
        self.log.append(entry)
        return result


def evaluate(component, replay):
    plan, settings = protocol()
    assert plan == run.read(DEST/"PROTOCOL_FROZEN.json")
    reference_audit = run.OUT / "verification/AUDIT.json"
    assert run.read(reference_audit)["sdk_replay_verified"]
    runner, _, dev = run.setup()
    live = dev.live
    from loguru import logger
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.metrics.agent_metrics import is_successful
    from tau2.registry import registry
    from tau2.runner.batch import run_single_task
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    logger.disable("tau2.utils.llm_utils")
    dev.configure()
    registry.register_agent_factory(runner.factory, runner.ARM)
    tasks = {row["id"]: Task.model_validate(row) for row in run.read(dev.DATA/"tasks.json")}
    target = DEST / component
    target.mkdir(exist_ok=True, parents=True)
    if not replay:
        with (target/"STARTED.json").open("x",encoding="utf-8") as lock:
            json.dump({"reference_audit_sha256": run.sha(reference_audit)}, lock)
        run.configure_model()
    assert run.read(target/"STARTED.json")["reference_audit_sha256"] == run.sha(reference_audit)
    dev.budget.MAX_CALLS = plan["batch_calls"]
    dev.budget.MAX_TOKENS = plan["batch_tokens"]
    dev.budget.MAX_PEAK_NANOS = round(plan["price_guard_usd"]*1e9)
    results, fees = [], []
    with TemporaryDirectory(dir=DEST) as tempdir:
        scratch = Path(tempdir)
        dev.budget.OUT = scratch if replay else target
        provider = llm_utils.completion
        def dispatch(**options):
            return current(**options)
        transport = dev.budget.BudgetedTransport(dispatch)
        with remove(component), patch.object(llm_utils,"completion", transport), \
             patch.object(llm_agent,"generate",live.dispatch("agent",llm_agent.generate)), \
             patch.object(user_simulator,"generate",live.dispatch("user",user_simulator.generate)):
            for index, task_id in enumerate(settings["sample"]):
                task = tasks[task_id]
                folder = target / "cases" / task_id
                folder.mkdir(parents=True,exist_ok=True)
                reference = run.OUT / "verification/full40" / runner.ARM / f"{index:03d}"
                current = ReplySource(folder,reference,live,provider,replay)
                meter = {"path": (scratch/f"meter_{index}.json") if replay else folder/"API_LEDGER.json",
                         "receipts": [],"roles": {k: dict(calls=0,tokens=0,reserved=0) for k in ("user","agent","judge")}}
                cfg = TextRunConfig(domain="retail",agent=runner.ARM,user="user_simulator",llm_agent=settings["models"],
                                   llm_user=settings["models"],llm_args_agent={"temperature":0},llm_args_user={"temperature":0},
                                   max_steps=settings["max_steps"],seed=settings["seed"])
                token = live.CURRENT.set(meter)
                try:
                    with open(os.devnull,"w") as quiet, redirect_stdout(quiet):
                        sim = run_single_task(cfg,task,seed=settings["seed"]).model_dump(mode="json")
                finally:
                    live.CURRENT.reset(token)
                assert not meter.get("problem") and all(r["status"]=="COMPLETE" for r in meter["receipts"])
                assert sim["termination_reason"] != "infrastructure_error" and len(meter["receipts"])==len(current.log)
                score = sim["reward_info"]
                assert len(score["nl_assertions"] or []) == len(task.evaluation_criteria.nl_assertions or [])
                clean = [visible(m) for m in sim["messages"]]
                base = run.read(reference/"TRAJECTORY.json")
                matches = clean == [visible(m) for m in base["messages"]]
                if current.first_difference is None:
                    assert len(current.log)==len(current.original) and matches
                    assert score["reward"]==base["reward_info"]["reward"] and sim["termination_reason"]==base["termination_reason"]
                events = trace_events(meter.get("private_notes",[]))
                fresh = [r for r in current.log if not r["shared"]]
                row = dict(task=task_id,success=is_successful(score["reward"]),reward=score["reward"],breakdown=score["reward_breakdown"],
                           full_success=is_successful(base["reward_info"]["reward"]),same_messages=matches,events=events,
                           first_difference=current.first_difference,logical_calls=len(current.log),new_calls=len(fresh),
                           logical_tokens=sum(r["tokens"] for r in current.log),new_tokens=sum(r["tokens"] for r in fresh),
                           visible_sha256=sha256(json.dumps(clean,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                           end=sim["termination_reason"])
                if not replay:
                    run.save(folder/"EXECUTION.json",dict(messages=clean,reward_info=score,events=events))
                else:
                    saved=run.read(folder/"EXECUTION.json")
                    assert saved["messages"]==clean and saved["reward_info"]==score and saved["events"]==events
                run.save(folder/"RESULT.json",row)
                run.save(folder/"CALLS_HASHED.json",current.log)
                fees.extend(dict(task=task_id,**r) for r in current.log)
                results.append(row)
        batch = run.read(dev.budget.OUT/"BATCH_USAGE.json")
        assert sum(r["logical_calls"] for r in results)==batch["calls"]
        assert sum(r["logical_tokens"] for r in results)==batch["tokens_or_reserved"]
        assert batch["calls"]<=plan["batch_calls"] and batch["tokens_or_reserved"]<=plan["batch_tokens"]
        run.save(target/"LOGICAL_USAGE.json",batch)
    full_only = [r["task"] for r in results if r["full_success"] and not r["success"]]
    removed_only = [r["task"] for r in results if r["success"] and not r["full_success"]]
    summary = dict(component=component,cases=len(results),strict_successes=sum(r["success"] for r in results),
                   full_successes=sum(r["full_success"] for r in results),full_only=full_only,removed_only=removed_only,
                   diverged=[r["task"] for r in results if r["first_difference"]],
                   new_calls=sum(r["new_calls"] for r in results),new_tokens=sum(r["new_tokens"] for r in results),
                   logical_calls=sum(r["logical_calls"] for r in results),logical_tokens=sum(r["logical_tokens"] for r in results),
                   role_counts=dict(Counter(r["role"] for r in fees if not r["shared"])),per_task=results)
    run.save(target/"CALLS_HASHED.json",fees)
    run.save(target/"RESULTS.json",summary)
    if replay:
        run.save(target/"OFFLINE_CHECK.json",dict(outcome_sha256=run.sha(target/"RESULTS.json"),
                 receipts_sha256=run.sha(target/"CALLS_HASHED.json"),verified=40,new_calls=summary["new_calls"]))
    print(component,"offline" if replay else "experiment","strict",summary["strict_successes"],"/40; divergent cases",
          summary["diverged"],"new provider calls",summary["new_calls"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","replay"))
    parser.add_argument("component",nargs="?",choices=COMPONENTS)
    args=parser.parse_args()
    if args.stage=="prepare":
        frozen,_ = protocol()
        run.save(DEST/"PROTOCOL_FROZEN.json",frozen)
        print("Registered four removals of individual Retail decision rules on all 40 tasks.")
    elif args.component is None:
        parser.error("The run and replay stages require a component.")
    elif args.stage=="replay":
        with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline component check")), \
             patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline component check")):
            evaluate(args.component,True)
    else:
        evaluate(args.component,False)
