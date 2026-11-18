"""Frozen 114-task matched comparison with budgeted ReAct/Reflexion adaptations."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json, os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import run_tau2_graph_live as live
from run_tau2_residual_trial import read_case_checkpoints, NO_FEEDBACK
from v28_rsi import tau2_method_baselines as baselines
from v28_rsi import tau2_dialogue_planner_feedback as repair
CERI=('ceri_graph_a','ceri_graph_ab','ceri_graph_abc')
METHODS=('llm_agent','matched_react','matched_reflexion',*CERI)
OUT=live.HERE/'studies/tau2_feedback_comparison_20261114'
SOURCE=live.HERE/'studies/tau2_planner_revision_base114_20261114'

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
    arms = METHODS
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
    repair.register(CERI)
    baselines.register()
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
        if arm in CERI:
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
                     "roles": {role: {"calls": 0, "tokens": 0, "reserved": 0} for role in ("agent", "user", "judge")}}
            cfg = TextRunConfig(domain=protocol.get("domain", "telecom"), agent=arm, user="user_simulator", llm_agent=live.MODEL,
                                llm_user=live.MODEL, llm_args_agent={"temperature": 0},
                                llm_args_user={"temperature": 0}, max_steps=protocol["max_steps"], seed=seed)
            info = {"arm": arm, "index": index, "task_id": task_id, "reward": 0, "success": False,
                    "scored": False, "policy_before": stream.policy_hash if stream else None}
            final_feedback = {"reader":None,"planner":None,"routes":[]}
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
                    final_feedback = repair.final_feedback(sim.messages or [])
                    stream.observe(index, final_feedback)
            except Exception as exc:
                info["termination"] = meter.get("problem") or type(exc).__name__
                info["error"] = type(exc).__name__
                import traceback
                live.durable_save(folder / "EXCEPTION.json", {"traceback":traceback.format_exc()})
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
                                  "feedback": final_feedback})
            if meter.get("private_notes"):
                live.durable_save(folder / "PRIVATE_NOTES.json",meter["private_notes"])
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
            with ThreadPoolExecutor(max_workers=3) as workers:
                reports = list(workers.map(run_arm, arms))
        rows = [row for branch, _ in reports for row in branch]
        reports_by_arm = {arm:{"n":len([r for r in rows if r["arm"]==arm]),
                                    "success":sum(r["success"] for r in rows if r["arm"]==arm),
                                    "scored":sum(r["scored"] for r in rows if r["arm"]==arm)} for arm in arms}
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


def prepare():
    import shutil
    from audit_tau2_feedback_offline import run
    with patch('socket.socket.connect',side_effect=AssertionError('offline')):
        run()
    if (OUT/'STARTED.json').exists():
        raise RuntimeError('Cannot replace launched protocol')
    prior=live.read(SOURCE/'PROTOCOL.json')
    pins=dict(prior['pins'])
    paths=[Path(__file__),Path(repair.__file__),Path(baselines.__file__),
           live.HERE/'audit_tau2_feedback_offline.py',OUT/'OFFLINE.json']
    pins.update({str(p.resolve()):live.sha(p) for p in paths})
    protocol={**prior,'arms':list(METHODS),'pins':pins,
              'scope':'114 official Telecom base tasks, 1 live paired trial, chronological online-learning development comparison',
              'learning_resets':'Each CERI arm starts empty. Offline learned state discarded. No v4 skills imported.',
              'planner_scope':'Unknown prerequisite selection and switching after locally verified repair with failed retest. No learned skip-check rule.',
              'baseline_sources':{'react':'https://react-lm.github.io/','reflexion':'https://github.com/noahshinn/reflexion'},
              'baseline_adaptation':'ReAct alternates metered private decision notes and actions; Reflexion adds up to four failed-retest reflections within the same dialogue. No simulator resets, hidden rewards or paper-score reproduction claim.',
              'ablations':{'llm_agent':'official stock agent','matched_react':'ReAct dialogue adaptation',
                           'matched_reflexion':'Reflexion dialogue adaptation','ceri_graph_a':'fixed CERI, no learned experience',
                           'ceri_graph_ab':'CERI plus bottom experience','ceri_graph_abc':'AB plus evidence-seeking planner experience'},
              'batch_call_cap':len(METHODS)*114*2*live.CALLS_PER_ROLE,
              'batch_token_cap':len(METHODS)*114*2*live.TOKENS_PER_ROLE,
              'historical_unknown_policy':'Never resend historical UNKNOWN request bodies; retain unresolved task slots and report coverage separately',
              'max_concurrent_arms':3}
    for k in ('four_trial_gate','development_only'):
        protocol.pop(k,None)
    snapshot=OUT/'SOURCE_SNAPSHOT';snapshot.mkdir(exist_ok=True)
    for file in pins:
        path=Path(file)
        if path.suffix=='.py':
            shutil.copy2(path,snapshot/(live.sha(path)[:12]+'_'+path.name))
    live.durable_save(OUT/'PROTOCOL.json',protocol)
    print('Frozen',len(protocol['sample']),'tasks x',len(METHODS),'arms',flush=True)


if __name__=='__main__':
    os.environ.setdefault('TAU2_DATA_DIR',str(live.TAU2/'data'))
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
    parser=ArgumentParser();parser.add_argument('stage',choices=('prepare','run','resume'))
    stage=parser.parse_args().stage
    if stage=='prepare':prepare()
    else:execute(full=True,resume=stage=='resume',destination=OUT,revision=repair)
