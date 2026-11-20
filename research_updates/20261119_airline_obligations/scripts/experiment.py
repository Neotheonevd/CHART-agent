"""Two paired Airline studies using official v0.1.2 conversations, real suffixes and fixed per-arm caps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import obligation_agent as policy
from obligation_agent import ARMS, HERE, native
import grade as prior_grade
import ordered_replay as ordered
import trial as prior
from response_bank import CALL_CAP, MAX_OUTPUT, TOKEN_CAP

ROOT = HERE.parents[1]
OUT = ROOT / "runs/tau2_airline_obligations50_20261119_01"
STUDIES = ("prior_prefix","fresh")
CHECK = ("status","conversation_sha256","database_sha256","seed","steps","termination","sequence","roles","tokens","intervention")


def seal(path, value):
    if path.exists():
        if native.load(path) != value:
            raise ValueError("Sealed material differs at " + str(path))
    else:
        native.save(path,value)


def pins():
    return {k:native.sha(HERE/k) for k in ("experiment.py","obligation_agent.py","evidence.py","account.py")}


def prepare():
    p = prior.verify()
    ordered.verify_amendment()
    tasks = p["tasks"]
    assert len(tasks) == len({r["task"] for r in tasks}) == 50
    official = native.load(prior.SOURCE_AUDIT)
    assert all(native.sha(native.NATIVE/path)==h for path,h in official["source_file_sha256"].items())
    for r in tasks:
        safe = prior.task_at(r)
        assert safe.evaluation_criteria is None and safe.ticket is None and safe.description is None
    archive = {}
    for r in tasks:
        folder = ordered.ORDERED/"cases"/r["task"]
        h = native.sha(folder/"native.json")
        assert h == native.load(folder/"native.sha256.json")["sha256"]
        archive[r["task"]] = h
    plan = dict(domain="airline",version=p["native_commit"],tasks=tasks,model=prior.MODEL,
        prior_protocol=native.sha(prior.OUT/"PROTOCOL.json"),prior_ordering=native.sha(ordered.FILES),historical_native=archive,
        code=pins(),studies=list(STUDIES),arms=list(ARMS),seed=prior.SEED,temperature=0,thinking="disabled",
        max_steps=200,max_errors=10,role_caps=CALL_CAP,output_cap=MAX_OUTPUT,token_cap=TOKEN_CAP,
        trigger="A closing, handoff or fact request with a customer-confirmed action lacking a scoped write receipt, or a reported disruption, requested remedy and a previously returned matching booking whose relevant segment/date still lacks a status read.",
        revision="At most one metered assistant revision. The original proposed turn is withheld. An ordinary assistant chooses the new action from the native tool schema and actual visible messages. All checks and actions obey the native policy.",
        controls="Native, evidence, same-trigger generic revision, remove authorization-receipt evidence and its trigger, remove known-flight status evidence and its trigger. Same step, role and token bounds. Prefix sharing requires identical role, full body and entire prior request/response chain. No copies between studies.",
        primary="On the fresh complete 50 native Airline tasks: full evidence versus native and versus same-trigger neutral, under official ALL reward. Promote the combined method only for strict gains against both. Report exact paired IDs, every ablation and loss.",
        secondary="Repeat on all 50 earlier known trajectories using their physical native replies up to divergence and new real user/agent replies for every divergent suffix. Report conditional-branch results separately. Rebuild all conversations, tool actions, final databases and official grades offline.",
        visibility="No evaluator labels, task ticket, gold actions or other arms' outcomes in inference. The simulator alone receives the public user scenario. The reviewer sees only the sanitized prior agent-visible transcript and the unsent proposal.",
        exposure="The previous 50 public tasks, aggregate failure diagnosis and a few unlabeled example prefixes informed design. The same 50 task definitions are reused in both studies. Neither fresh replies nor divergent suffixes were seen before freeze.",
        source="https://github.com/sierra-research/tau2-bench/tree/"+p["native_commit"])
    OUT.mkdir(parents=True,exist_ok=True)
    seal(OUT/"PROTOCOL.json",plan)
    seal(OUT/"PROTOCOL_FROZEN.json",dict(sha256=native.sha(OUT/"PROTOCOL.json")))
    print("Protocol frozen",native.sha(OUT/"PROTOCOL.json"),len(tasks),"tasks,",len(ARMS),"arms",flush=True)


def verify():
    p = native.load(OUT/"PROTOCOL.json")
    assert native.sha(OUT/"PROTOCOL.json") == native.load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    if p["code"] != pins():
        fix = native.load(OUT/"RUNTIME_AMENDMENT.json")
        assert fix["initial"]==p["code"] and fix["runtime"]==pins() and fix["protocol"]==native.sha(OUT/"PROTOCOL.json")
    assert p["prior_protocol"] == native.sha(prior.OUT/"PROTOCOL.json") and p["prior_ordering"] == native.sha(ordered.FILES)
    assert prior.verify()["tasks"] == p["tasks"]
    return p


def amend_runtime():
    p = native.load(OUT/"PROTOCOL.json")
    assert not list(OUT.glob("*/cases/*/bank/*/api.json")) and not list(OUT.glob("*/cases/*/*.sha256.json"))
    assert p["code"] == {name:native.sha(OUT/"initial_source"/name) for name in p["code"]}
    current = pins()
    assert current["obligation_agent.py"]==p["code"]["policy.py"]
    assert all(current[k]==p["code"][k] for k in ("evidence.py","account.py"))
    seal(OUT/"RUNTIME_AMENDMENT.json",dict(initial=p["code"],runtime=current,protocol=native.sha(OUT/"PROTOCOL.json"),
         new_model_calls_at_amendment=0,reason="Windows child processes inherited search paths placing the older state_contracts/policy.py first. Both initial launches stopped at import, before a provider request. Renamed the new agent module without changing its bytes. The detector, prompts, trial arms and evaluator are unchanged."))


def seed_slots(task, folder, slots):
    source = prior.OUT/"cases"/task/"bank"
    for item in slots:
        slot = item["slot"]
        src, dst = source/slot, folder/"bank"/slot
        src_api = native.load(src/"api.json")
        receipt, = src_api["receipts"]
        assert receipt["status"] == "COMPLETE" and receipt["response_sha256"] == item["response"]
        assert native.sha(src/receipt["wire_response_file"]) == item["response"]
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            temp = dst.with_suffix(".copying")
            shutil.copytree(src,temp,dirs_exist_ok=True)
            assert native.sha(temp/"api.json") == native.sha(src/"api.json")
            temp.rename(dst)
        assert native.sha(dst/"api.json") == native.sha(src/"api.json")


def episode(safe, mode, folder, live):
    with patch.object(prior,"participants",policy.participants), patch.object(native.API,"Orchestrator",ordered.CheckedOrder):
        return prior.conversation(safe,mode,ordered.DeliveredBank(folder,live=live))


def sealed_case(folder, arm):
    path = folder/(arm+".json")
    assert native.sha(path) == native.load(folder/(arm+".sha256.json"))["sha256"]
    return native.load(path)


def simulate(study, row, task_pin):
    task = row["task"]
    safe = prior.task_at(row)
    folder = OUT/study/"cases"/task
    native.configure_key()
    old = None
    if study == "prior_prefix":
        old_path = ordered.ORDERED/"cases"/task/"native.json"
        assert native.sha(old_path) == task_pin
        old = native.load(old_path)
        seed_slots(task,folder,old["sequence"])
    order = list(ARMS[1:])
    shift = int(task) % len(order)
    for mode in ["native",*order[shift:],*order[:shift]]:
        if (folder/(mode+".sha256.json")).exists():
            rec = sealed_case(folder,mode)
        else:
            try:
                rec = episode(safe,mode,folder,True)
            except (native.StopNativeCase,prior.IncompleteReceipt) as exc:
                seal(folder/"INTERRUPTION.json",dict(study=study,task=task,arm=mode,reason=getattr(exc,"kind",str(exc))))
                raise RuntimeError(f"Incomplete external exchange for {study}/{task}/{mode}") from exc
            seal(folder/(mode+".json"),rec)
            seal(folder/(mode+".sha256.json"),dict(sha256=native.sha(folder/(mode+".json"))))
        if mode == "native" and old:
            assert all(rec[k] == old[k] for k in CHECK), (study,task,"original native path differs")
    return task


def trajectories(plan):
    pins = {}
    for study in STUDIES:
        for row in plan["tasks"]:
            folder = OUT/study/"cases"/row["task"]
            for mode in ARMS:
                sealed_case(folder,mode)
                pins[f"{study}/{row['task']}/{mode}"] = native.sha(folder/(mode+".json"))
    return pins


def grade_case(study,row):
    task = row["task"]
    original = next(t for t in prior.get_tasks() if t.id == task)
    assert native.digest(original.model_dump(mode="json")) == row["official_task_sha256"]
    folder = OUT/study/"cases"/task
    native.configure_key()
    if study == "prior_prefix":
        seed_slots(task,folder,native.load(ordered.ORDERED/"cases"/task/"native.reward.json")["judge_sequence"])
    for arm in ARMS:
        path = folder/(arm+".reward.json")
        if not path.exists():
            result = prior_grade.official_grade(folder,sealed_case(folder,arm),original,live=True)
            seal(path,result)
    return task


def main(stage, study):
    if stage == "prepare":
        return prepare()
    if stage == "amend-runtime":
        return amend_runtime()
    plan = verify()
    if stage == "freeze":
        seals = trajectories(plan)
        seal(OUT/"TRAJECTORIES_FROZEN.json",dict(protocol=native.sha(OUT/"PROTOCOL.json"),sha256=seals))
        print("Sealed",len(seals),"complete scheduled trial records",flush=True)
        return
    if stage == "judge":
        assert native.load(OUT/"TRAJECTORIES_FROZEN.json")["sha256"] == trajectories(plan)
    rows = plan["tasks"]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(simulate,study,r,plan["historical_native"][r["task"]]) if stage=="live"
                   else pool.submit(grade_case,study,r) for r in rows]
        for future in as_completed(futures):
            print(study,stage,future.result(),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=("prepare","amend-runtime","live","freeze","judge"))
    cli.add_argument("study",choices=STUDIES,nargs="?")
    args = cli.parse_args()
    if args.stage in ("live","judge") and args.study is None:
        cli.error("Choose a study")
    main(args.stage,args.study)
