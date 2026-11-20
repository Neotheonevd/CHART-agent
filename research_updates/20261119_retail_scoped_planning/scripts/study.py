"""Run Retail from the official native entry with frozen, train-only receipt experience."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack,redirect_stderr,redirect_stdout
import json
import os
from pathlib import Path
import random
import socket
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=Path(os.environ.get("COREX_RETAIL_SCOPE_OUT",ROOT/"runs/tau2_retail_scope114_20261119_01")).resolve()
if not (HERE/"run_pair.py").is_file():
    sys.path.insert(0,str(HERE.parent/"retail_peer_replication_20261119"))
import retail_bank
import retail_evidence as evidence
import run_pair as store
from scope_agent import ARMS,make_agent


def pins():
    return {p.name:store.sha(p) for p in [Path(__file__),HERE/"scope_agent.py",HERE/"retail_evidence.py",HERE/"retail_bank.py",Path(store.__file__)]}


def prepare():
    raw=store.read(store.PEER/"records/PROTOCOL.json")
    directory=store.OFFICIAL/"data/tau2/domains/retail"
    splits=store.read(directory/"split_tasks.json")
    seed_order=list(splits["train"])
    random.Random(20261117).shuffle(seed_order)
    known=seed_order[:8]
    order=known+sorted(set(seed_order)-set(known),key=lambda k:evidence.digest(["retail-evidence-transfer-20261119",k]))
    test=splits["test"]
    assert test==raw["sample"] and len(set(order)|set(test))==114 and len(order)==74 and len(test)==40
    cohorts=dict(fit=order[:37],validation=order[37:],test_A=test,test_B=test)
    protocol=dict(official="937fe68bbcc41b81dd1471dea385224ae0662148",peer="bdffd3ccfeabd8c48f3844e0476269a8298c4bb4",
        code=pins(),data={n:store.sha(directory/n) for n in ("tasks.json","split_tasks.json","db.json","policy.md")},
        peer_manifest=store.sha(store.PEER/"records/INPUT_SHA256.json"),peer_protocol=store.sha(store.PEER/"records/PROTOCOL.json"),
        cohorts=cohorts,known_train_pilot=known,arms=list(ARMS),model=raw["model"],seed=raw["paired_seed"],max_steps=raw["max_steps"],
        max_calls_per_role=raw["calls_per_role_per_case"],max_tokens_per_role=raw["tokens_per_role_per_case"],max_output=2048,
        aggregate=dict(calls=raw["batch_call_cap"],tokens=raw["batch_token_cap"],nanos=round(raw["peak_price_budget_usd"]*1e9)),
        design="New stock simulations on 37 official train cases, with evaluation criteria, ticket and description removed. The learner takes order receipts only; a transition or tender example needs successful observed before/action/after evidence on at least two different training tasks. Freeze the examples before running the other 37 train cases and the full official test40 in two independent draws. The known eight historical collaborator pilot IDs are confined to fit. Our design used public policy and previously exposed test examples; the official test is development-exposed.",
        agent="The exact frozen collaborator controller acts first. Intervene on joint action proposals containing a write, or a return versus price-difference payment contradiction attached to observed receipts. Ask the original model to revise at most once per type. Evidence links operations, order state, current tender and authorized scope. Never supply hidden evaluator actions, labels or simulated user scenario to the agent. All actors use the same official schemas, model, policy and per-role/aggregate caps.",
        comparisons="Frozen collaborator, full, remove payment scope, remove operation ordering, remove training memory while keeping current evidence, same-trigger neutral revision, and official stock. Exact role, complete request and the entire prior response path must match before reusing an SDK response within a case and draw. Store new responses for all diverging suffixes. Each arm counts every logical call even when shared. No sharing between draws, training or task IDs.",
        primary="Promote for success only if full records strictly more official ALL successes than peer in each of the whole validation37, independent test_A40, and test_B40 cohorts. Separately examine mechanism versus neutral and each ablation, rule-hit coverage, logical tokens/calls and parallel-write proposals sent to the environment. For efficiency, require success no lower and strictly fewer logical tokens than peer in all three comparisons. Report ties, all losses and infrastructure outcomes at scheduled denominators. Success requires official database and communication/NL checks.",
        accounting="One physical receipt for each unique case+draw+previous-path+role+SDK request; no resubmission of unresolved requests. Track metered tokens; the historical USD price guard is an admission heuristic, not the supplier bill.")
    OUT.mkdir(exist_ok=True,parents=True)
    store.save(OUT/"PROTOCOL.json",protocol)
    store.save(OUT/"PROTOCOL_FROZEN.json",{"sha256":store.sha(OUT/"PROTOCOL.json")})
    retail_bank.setup_db(OUT)
    print("frozen",[(k,len(v)) for k,v in cohorts.items()],"arms",len(ARMS),flush=True)


def plan():
    p=store.read(OUT/"PROTOCOL.json")
    assert store.sha(OUT/"PROTOCOL.json")==store.read(OUT/"PROTOCOL_FROZEN.json")["sha256"] and p["code"]==pins()
    assert p["peer_manifest"]==store.sha(store.PEER/"records/INPUT_SHA256.json") and p["peer_protocol"]==store.sha(store.PEER/"records/PROTOCOL.json")
    assert all(store.sha(store.OFFICIAL/"data/tau2/domains/retail"/n)==h for n,h in p["data"].items())
    return p


def freeze_memory():
    p=plan()
    traces=[]
    for c in p["cohorts"]["fit"]:
        folder=OUT/"fit/cases"/c/"stock"
        reg=store.read(folder/"RESULT.json")
        assert reg["conversation_sha256"]==store.sha(folder/"MESSAGES.json") and reg["score"] is None
        assert not reg["incomplete"], "Training run contains an unresolved trajectory"
        traces.append((c,store.read(folder/"MESSAGES.json")))
    memory=evidence.train(traces)
    store.save(OUT/"MEMORY.json",memory)
    store.save(OUT/"MEMORY_FROZEN.json",dict(sha256=store.sha(OUT/"MEMORY.json"),source_cases=p["cohorts"]["fit"],
              traces={c:store.sha(OUT/"fit/cases"/c/"stock/MESSAGES.json") for c,_ in traces}))
    print("memory",len(memory),"receipt patterns,",sum(f["eligible"] for f in memory),"eligible from distinct tasks",flush=True)


def visible(m):
    keys=("role","content","id","turn_idx","tool_calls","requestor","error","usage")
    return {k:m[k] for k in keys if k in m}


def initialize(p,cohort,replay):
    global P,COHORT,REPLAY,MEM,DEV,PEER,TASKS
    P,COHORT,REPLAY=p,cohort,replay
    if not replay:
        store.configure_model()
    PEER,_,DEV=store.setup()
    DEV.configure()
    from loguru import logger
    from tau2.data_model.tasks import Task
    from tau2.registry import registry
    logger.remove()
    if cohort=="fit":
        MEM=[]
    else:
        assert store.sha(OUT/"MEMORY.json")==store.read(OUT/"MEMORY_FROZEN.json")["sha256"]
        MEM=store.read(OUT/"MEMORY.json")
    for mode in ARMS:
        if mode not in ("peer","stock"):
            def factory(tools,domain_policy,llm,llm_args,_arm=mode,**_):
                return make_agent(_arm,MEM,tools,domain_policy,llm,llm_args)
            registry.register_agent_factory(factory,"retail_scope_"+mode)
    registry.register_agent_factory(PEER.factory,PEER.ARM)
    TASKS={t["id"]:Task.model_validate(t) for t in store.read(DEV.DATA/"tasks.json") if t["id"] in p["cohorts"][cohort]}
    assert DEV.live.CALLS_PER_ROLE==p["max_calls_per_role"] and DEV.live.TOKENS_PER_ROLE==p["max_tokens_per_role"]
    assert DEV.live.OUTPUT_CAP==p["max_output"]


def episode(task,arm,scratch):
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.metrics.agent_metrics import is_successful
    from tau2.runner.batch import run_single_task
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    path=OUT/COHORT/"cases"/task.id/arm
    path.mkdir(parents=True,exist_ok=True)
    bank=retail_bank.Bank(OUT,COHORT,arm,task.id,llm_utils.completion,DEV.live,DEV.budget.charge,P["aggregate"],store,REPLAY)
    transport=DEV.budget.BudgetedTransport.__bases__[0](bank)
    meter=dict(path=(scratch/"api.json") if REPLAY else path/"API_LEDGER.json",receipts=[],roles={r:dict(calls=0,tokens=0,reserved=0) for r in ("agent","user","judge")})
    cfg=TextRunConfig(domain="retail",agent={"stock":"llm_agent","peer":PEER.ARM}.get(arm,"retail_scope_"+arm),user="user_simulator",
                      llm_agent=P["model"],llm_user=P["model"],llm_args_agent={"temperature":0},llm_args_user={"temperature":0},
                      max_steps=P["max_steps"],seed=P["seed"])
    token=DEV.live.CURRENT.set(meter)
    try:
        with ExitStack() as context:
            if REPLAY:
                context.enter_context(patch.object(socket.socket,"connect",side_effect=AssertionError("Offline native replay")))
                context.enter_context(patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline native replay")))
            context.enter_context(patch.object(llm_utils,"completion",transport))
            context.enter_context(patch.object(llm_agent,"generate",DEV.live.dispatch("agent",llm_agent.generate)))
            context.enter_context(patch.object(user_simulator,"generate",DEV.live.dispatch("user",user_simulator.generate)))
            with open(os.devnull,"w") as q,redirect_stdout(q),redirect_stderr(q):
                sim=run_single_task(cfg,task,seed=P["seed"]).model_dump(mode="json")
    finally:
        DEV.live.CURRENT.reset(token)
    incomplete=bool(meter.get("problem")) or sim["termination_reason"] in {"infrastructure_error","agent_error","user_error","unexpected_error"}
    if incomplete or len(meter["receipts"])!=len(bank.records):
        raise RuntimeError(f"Unresolved {COHORT}/{task.id}/{arm}: {meter.get('problem') or sim['termination_reason']}")
    messages=[visible(m) for m in sim["messages"]]
    score=None if COHORT=="fit" else sim["reward_info"]
    if COHORT!="fit" and score is None:
        raise RuntimeError("Official Retail evaluation returned no reward")
    if score is not None:
        assert len(score["nl_assertions"] or [])==len(task.evaluation_criteria.nl_assertions or [])
    notes=meter.get("private_notes",[])
    store.save(path/"MESSAGES.json",messages)
    store.save(path/"ACTIONS.json",notes)
    store.save(path/"CALLS.json",bank.records)
    store.save(path/"GRADE.json",score)
    row=dict(task=task.id,arm=arm,termination=sim["termination_reason"],incomplete=incomplete,
             conversation_sha256=store.sha(path/"MESSAGES.json"),calls_sha256=store.sha(path/"CALLS.json"),
             actions_sha256=store.sha(path/"ACTIONS.json"),grade_sha256=store.sha(path/"GRADE.json"),
             score=None if score is None else score["reward"],success=None if score is None else is_successful(score["reward"]),
             logical_calls=len(bank.records),logical_tokens=sum(r["tokens"] for r in bank.records))
    store.save(path/"RESULT.json",row)
    return row


def simulate(case):
    task=TASKS[case]
    if COHORT=="fit":
        task=task.model_copy(update=dict(ticket=None,description=None,evaluation_criteria=None))
        arms=["stock"]
    else:
        others=sorted(set(ARMS)-{"peer"},key=lambda a:evidence.digest([COHORT,case,a]))
        arms=["peer",*others]
    with TemporaryDirectory(dir=OUT) as temp:
        for arm in arms:
            final=OUT/COHORT/"cases"/case/arm/"RESULT.json"
            if final.exists() and not REPLAY:
                r=store.read(final)
                assert r["conversation_sha256"]==store.sha(final.parent/"MESSAGES.json") and r["calls_sha256"]==store.sha(final.parent/"CALLS.json")
            else:
                episode(task,arm,Path(temp))
    return case


def execute(cohort,replay,workers):
    p=plan()
    ids=p["cohorts"][cohort]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(p,cohort,replay)) as pool:
        futures=[pool.submit(simulate,c) for c in ids]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n==1 or n%8==0 or n==len(ids):
                print(cohort,"replay" if replay else "live",n,"/",len(ids),flush=True)
    filename="REPLAYED.json" if replay else "SEALED.json"
    hashes={f"{c}/{a}":store.sha(OUT/cohort/"cases"/c/a/"RESULT.json") for c in ids for a in (["stock"] if cohort=="fit" else ARMS)}
    store.save(OUT/cohort/filename,{"protocol":store.sha(OUT/"PROTOCOL.json"),"cases":hashes})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","live","memory","replay"))
    parser.add_argument("cohort",nargs="?",choices=("fit","validation","test_A","test_B"))
    parser.add_argument("--workers",type=int,choices=range(1,13),default=6)
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare()
    elif args.stage=="memory":
        freeze_memory()
    else:
        if args.cohort is None:
            parser.error("Choose a cohort")
        execute(args.cohort,args.stage=="replay",args.workers)
