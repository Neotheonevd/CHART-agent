"""Prospective paired Airline trials. Prepare and seal all 50 tasks before paid work."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import random

from agent_policy import ARCHIVE, BRIDGE, MODEL, MODES, ROOT, get_environment, get_tasks, native, participants
from response_bank import Bank, CALL_CAP, IncompleteReceipt, MatchedCap, MAX_OUTPUT, TOKEN_CAP


HERE = Path(__file__).resolve().parent
OUT = ROOT / "runs/tau2_airline_live50_20261118_01"
SCOPE = ROOT / "runs/tau2_airline_scope_20261118/NATIVE_PREFLIGHT.json"
SOURCE_AUDIT = ARCHIVE / "reports/TAU2_V012_SOURCE_AUDIT_20261116.json"
SEED = random.Random(300).randint(0, 1_000_000)
WORKERS = 6


def pinned_code():
    files = [HERE / name for name in ("agent_policy.py", "response_bank.py", "trial.py", "grade.py")]
    files += [ROOT / "scripts/airline_prefix_guard.py"]
    files += [ROOT / "scripts/airline_transfer_20261118" / name for name in (
        "run.py", "candidates.py", "state_contracts/policy.py", "state_contracts/study.py")]
    files += [BRIDGE / name for name in ("native_bridge.py", "native_transport.py", "run_native.py")]
    return {p.relative_to(ROOT.parent).as_posix(): native.sha(p) for p in files}


def prepare():
    scope = native.load(SCOPE)
    sources = native.load(SOURCE_AUDIT)
    assert sources["commit"] == scope["native_commit"]
    assert all(native.sha(native.NATIVE / name) == h for name, h in sources["source_file_sha256"].items())
    assert all(native.sha(native.NATIVE / name) == h for name, h in scope["source_files_sha256"].items())
    tasks = get_tasks()
    assert [t.id for t in tasks] == scope["ordered_public_task_ids"] and len(tasks) == 50
    # The official ALL evaluator also calls a model for auxiliary NL checks.
    assert all({r.value for r in t.evaluation_criteria.reward_basis} == {"DB", "COMMUNICATE"} for t in tasks)
    rows = []
    for task in tasks:
        safe = native.inference_task(task)
        assert safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
        rows.append(dict(task=task.id, inference_sha256=native.digest(safe.model_dump(mode="json")),
                         official_task_sha256=native.digest(task.model_dump(mode="json"))))
    protocol = dict(
        native_commit=scope["native_commit"], scope_sha256=native.sha(SCOPE),
        source_audit_sha256=native.sha(SOURCE_AUDIT), code=pinned_code(), tasks=rows,
        domain="airline", arms=list(MODES), model=MODEL, temperature=0, thinking="disabled",
        official_experiment_seed=300, trial_seed=SEED, trials_per_task=1, max_steps=200, max_errors=10,
        role_call_caps=CALL_CAP, max_logical_tokens_per_episode=TOKEN_CAP, max_output_tokens=MAX_OUTPUT,
        exposure="All 50 public tasks appeared in earlier archived-dialogue development. Fresh trajectories on known tasks.",
        method="Before the first proposed itinerary/departure/eligibility policy violation, withhold the batch and allow one privately metered model replan. A repeated identical write in this immediate revision is suppressed; other revised calls are preserved. Later turns use the native agent.",
        arms_description="Native LLMAgent and simulated user. Evidence adds the active policy reason and prior observed message indices to the replan. Neutral uses the same detector, veto, extra model call opportunity and fallback without the reason or citations.",
        coupling="Within one task, share a provider reply only when every previous provider request/return in the chain and the entire current provider body and role match. All reuses count toward each arm's native request and token limits. Every divergent agent/user request needs its own real return. No old archived answers.",
        model_seed="Native participant seed follows the release runner. The DeepSeek wire omits seed; exact-prefix coupling supplies paired randomness up to divergence.",
        scoring="Freeze all trajectories before official ALL grading. Use the same DeepSeek model for its auxiliary NL assertions. The official Airline reward multiplies DB and communication. Count the judge against each arm's budget; keep it isolated from the agents. Publish paired outcomes, trigger coverage and usage. Independent native re-execution must match each conversation and final database.",
        primary="Evidence minus native, successes over all 50 scheduled tasks; separately show incomplete trajectories if any.",
        secondary="Evidence minus neutral on all 50. This isolates evidence at an already-triggered review; it does not estimate all effects of the detector or of cross-task learning.",
        execution="All 50 in fixed official order, no score-dependent expansion, 6 isolated task processes. Same task uses native first; evidence/neutral suffix order alternates by task index. No automatic resend of an uncertain request.",
        reference="https://github.com/sierra-research/tau2-bench/tree/40f46d3540dc95aca145ddecb0464fdd9a1e8c15",
    )
    OUT.mkdir(exist_ok=False, parents=True)
    native.save(OUT / "PROTOCOL.json", protocol)
    native.save(OUT / "PROTOCOL_FROZEN.json", {"sha256": native.sha(OUT / "PROTOCOL.json")})
    print(json.dumps({"frozen": 50, "arms": MODES, "trial_seed": SEED, "new_model_calls": 0}))


def verify():
    p = native.load(OUT / "PROTOCOL.json")
    assert native.sha(OUT / "PROTOCOL.json") == native.load(OUT / "PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"] == pinned_code() and p["scope_sha256"] == native.sha(SCOPE)
    assert p["source_audit_sha256"] == native.sha(SOURCE_AUDIT)
    return p


def conversation(task, mode, bank, one_request=False):
    env = get_environment()
    agent, user = participants(task, env, mode)
    orch = native.API.Orchestrator(domain="airline", agent=agent, user=user, environment=env,
                                   task=task, max_steps=200, max_errors=10, seed=SEED)
    native.ROUTER.current = bank
    try:
        if one_request:
            orch.initialize()
            while not bank.sequence and not orch.done:
                orch.step()
            assert len(bank.sequence) == 1
            return None
        status = "complete"
        try:
            sim = orch.run().model_dump(mode="json")
        except MatchedCap:
            sim = None
            status = "matched_cap"
        messages = sim["messages"] if sim else [m.model_dump(mode="json") for m in orch.trajectory]
        # The live judge only sees original agent/user/tool messages, never the withheld proposal.
        normalized = [{k: v for k, v in m.items() if k != "timestamp"} for m in messages]
        return dict(status=status, simulation=sim, conversation_sha256=native.digest(normalized),
                    database_sha256=env.get_db_hash(), seed=SEED, steps=orch.step_count,
                    termination=sim["termination_reason"] if sim else status,
                    sequence=bank.sequence, roles=dict(bank.roles), tokens=bank.tokens,
                    intervention=getattr(agent, "intervention", None))
    finally:
        native.ROUTER.current = None


def task_at(row):
    task = next(t for t in get_tasks() if t.id == row["task"])
    assert native.digest(task.model_dump(mode="json")) == row["official_task_sha256"]
    safe = native.inference_task(task)
    assert native.digest(safe.model_dump(mode="json")) == row["inference_sha256"]
    return safe


def simulate(row, one_request=False):
    safe = task_at(row)
    folder = OUT / "cases" / row["task"]
    native.configure_key()
    if one_request:
        bank = Bank(folder, live=True)
        conversation(safe, "native", bank, one_request=True)
        print(json.dumps({"first_official_task": row["task"], "real_receipt": bank.sequence[0]}))
        return
    modes = MODES if int(row["task"]) % 2 == 0 else ("native", "neutral", "evidence")
    for mode in modes:
        path = folder / (mode + ".json")
        seal = folder / (mode + ".sha256.json")
        if seal.is_file():
            assert native.sha(path) == native.load(seal)["sha256"]
            continue
        try:
            record = conversation(safe, mode, Bank(folder, live=True))
        except (native.StopNativeCase, IncompleteReceipt) as exc:
            reason = getattr(exc, "kind", type(exc).__name__)
            native.save(folder / "INTERRUPTION.json", {"arm": mode, "reason": reason})
            return {"task": row["task"], "status": "interrupted", "reason": reason}
        native.save(path, record)
        native.save(seal, {"sha256": native.sha(path)})
    return {"task": row["task"], "status": "sealed"}


def live(rows):
    pending = iter(rows)
    finished = []
    stop = False
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {}
        def schedule():
            row = next(pending, None)
            if row:
                jobs[pool.submit(simulate, row)] = row["task"]
        for _ in range(min(WORKERS, len(rows))):
            schedule()
        while jobs:
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                task_id = jobs.pop(job)
                try:
                    result = job.result()
                except Exception as exc:
                    result = {"task": task_id, "status": "error", "reason": type(exc).__name__}
                    import traceback
                    traceback.print_exc(limit=6)
                finished.append(result)
                stop |= result["status"] != "sealed"
                print(json.dumps(result), flush=True)
            native.save(OUT / "PROGRESS.json", {"finished": finished, "draining": stop})
            if not stop:
                for _ in done:
                    schedule()
    return all(r["status"] == "sealed" for r in finished) and len(finished) == len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "canary", "live"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        rows = verify()["tasks"]
        if args.phase == "canary":
            simulate(rows[0], one_request=True)
        else:
            raise SystemExit(0 if live(rows) else 1)
