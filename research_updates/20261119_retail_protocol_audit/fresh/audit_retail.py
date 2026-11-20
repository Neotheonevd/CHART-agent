"""Replay one Retail arm from captured SDK returns, then publish only decisions, verdicts, hashes and usage."""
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


def visible(m):
    keep=("role","content","id","turn_idx","tool_calls","requestor","error","usage")
    return {k:m[k] for k in keep if k in m}


def trace_events(notes):
    events = []
    for item in notes:
        if "local_repair_dispute" in item:
            checks = item["local_repair_dispute"]
            event = {"kind": "local_repair_dispute", "unresolved": len(item["unresolved_after_recheck"])}
            refs = checks if isinstance(checks, list) else [checks]
            event["source_handles"] = [{k: v for k, v in ref.items() if k.endswith("_source")}
                                       for ref in refs if isinstance(ref, dict)]
            events.append(event)
            continue
        for kind, detail in item.items():
            if isinstance(detail, dict):
                handles = {k: v for k, v in detail.items() if k.endswith("_source")}
                events.append({"kind": kind, "condition": detail.get("condition"), "source_handles": handles})
            else:
                events.append({"kind": kind})
    return events


def register(arm, runner, dev):
    from tau2.registry import registry
    dev.configure()
    if arm=="verification":
        registry.register_agent_factory(runner.factory,runner.ARM)


def one(task, arm, index, settings, dev, temp):
    import litellm
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.metrics.agent_metrics import is_successful
    from tau2.runner.batch import run_single_task
    from tau2.user import user_simulator
    from tau2.utils import llm_utils
    arm_name=run.ARMS[arm]
    folder=run.OUT/arm/"full40"/arm_name/f"{index:03d}"
    record=run.read(folder/"RESULT.json")
    assert record["task_id"]==task.id and record["index"]==index and record["arm"]==arm_name
    fees=run.read(folder/"API_LEDGER.json")
    original=run.read(folder/"TRAJECTORY.json")
    compact=[]
    assert all(r["status"]=="COMPLETE" for r in fees["receipts"]) and not fees["problem"]
    assert len(fees["receipts"])==record["calls"] and record["reserved"]==record["unknown"]==0
    assert len(list((folder/"sdk").glob("*/response.json")))==record["calls"]
    meter=dict(path=temp/f"{index:03d}.json",receipts=[],roles={k:dict(calls=0,tokens=0,reserved=0) for k in ("agent","user","judge")})
    def raw(**options):
        j=len(compact)
        receipt=fees["receipts"][j]
        saved=folder/"sdk"/f"{j+1:03d}"
        body=run.read(saved/"request.json");response=run.read(saved/"response.json")
        wire=json.dumps(options,sort_keys=True,ensure_ascii=False,default=str).encode("utf-8")
        assert sha256(wire).hexdigest()==body["request_sha256"]==receipt["request_sha256"]
        assert all(options[k]==v for k,v in body["provider_fields"].items())
        assert body["role"]==receipt["role"]==dev.live.ROLE.get()
        assert response["model"]=="deepseek-flash" and response["id"] and response["usage"]["total_tokens"]==receipt["tokens"]
        compact.append(dict(arm=arm,task=task.id,ordinal=j,role=receipt["role"],request=body["request_sha256"],
                  decoded_response_sha256=run.sha(saved/"response.json"),response_id_sha256=sha256(response["id"].encode()).hexdigest(),
                  model=response["model"],fingerprint=response.get("system_fingerprint"),usage=response["usage"],status=receipt["status"]))
        return litellm.ModelResponse(**response)
    transport=dev.budget.BudgetedTransport.__bases__[0](raw)
    cfg=TextRunConfig(domain="retail",agent=arm_name,user="user_simulator",llm_agent=settings["models"],llm_user=settings["models"],
        llm_args_agent={"temperature":0},llm_args_user={"temperature":0},max_steps=settings["max_steps"],seed=settings["seed"])
    live=dev.live
    token=live.CURRENT.set(meter)
    try:
        with patch.object(llm_utils,"completion",transport),patch.object(llm_agent,"generate",live.dispatch("agent",llm_agent.generate)), \
            patch.object(user_simulator,"generate",live.dispatch("user",user_simulator.generate)), \
            patch.object(socket.socket,"connect",side_effect=AssertionError("Network disabled in replay")), \
            patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Network disabled in replay")):
            with open(os.devnull,"w") as quiet, redirect_stdout(quiet):
                result=run_single_task(cfg,task,seed=settings["seed"]).model_dump(mode="json")
    finally:
        live.CURRENT.reset(token)
    assert len(compact)==len(fees["receipts"])==len(meter["receipts"])
    assert meter["roles"]==fees["roles"]
    assert [visible(m) for m in result["messages"]]==[visible(m) for m in original["messages"]]
    assert result["termination_reason"]==original["termination_reason"]==record["termination"]
    score=result["reward_info"]
    for key in ("reward","db_check","env_assertions","action_checks","nl_assertions","communicate_checks","reward_basis","reward_breakdown"):
        assert score[key]==original["reward_info"][key], (arm,task.id,key)
    assert record["scored"] and record["reward"]==score["reward"] and record["success"]==is_successful(score["reward"])
    assert len(score["nl_assertions"] or [])==len(task.evaluation_criteria.nl_assertions or [])
    assert sum(x["usage"]["total_tokens"] for x in compact)==record["tokens"]
    notes=run.read(folder/"PRIVATE_NOTES.json") if (folder/"PRIVATE_NOTES.json").exists() else []
    assert meter.get("private_notes",[])==notes
    events=trace_events(notes)
    return dict(task=task.id,success=record["success"],reward=score["reward"],breakdown=score["reward_breakdown"],
                termination=record["termination"],required_nl=len(task.evaluation_criteria.nl_assertions or []),
                scored_nl=len(score["nl_assertions"] or []),call_count=len(compact),tokens=record["tokens"],events=events),compact


def audit(arm, index):
    settings=run.verify()
    runner,baseline,dev=run.setup()
    from loguru import logger
    logger.disable("tau2.utils.llm_utils")
    register(arm,runner,dev)
    from tau2.data_model.tasks import Task
    tasks={r["id"]:Task.model_validate(r) for r in run.read(dev.DATA/"tasks.json")}
    rows=[];ledger=[]
    with TemporaryDirectory(dir=run.OUT) as tmp:
        for i,c in enumerate(settings["sample"]):
            if index is not None and index!=i: continue
            row,fees=one(tasks[c],arm,i,settings,dev,Path(tmp));rows.append(row);ledger.extend(fees)
    if index is not None:
        print("Offline native replay matches",arm,rows[0]["task"],len(ledger),"requests",flush=True)
        return
    assert len(rows)==40 and len(ledger)==len({r["response_id_sha256"] for r in ledger})
    source=run.read(run.OUT/arm/"full40/RESULTS.json")
    assert not source["stopped"] and [r["task_id"] for r in source["rows"]]==settings["sample"]
    for i,row in enumerate(source["rows"]):
        assert row == run.read(run.OUT/arm/"full40"/run.ARMS[arm]/f"{i:03d}"/"RESULT.json")
    total=run.read(run.OUT/arm/"full40/BATCH_USAGE.json")
    assert sum(r["usage"]["total_tokens"] for r in ledger)==total["tokens_or_reserved"] and total["calls"]==len(ledger)
    run.save(run.OUT/arm/"RECEIPTS_HASHED.json",ledger)
    run.save(run.OUT/arm/"AUDIT.json",dict(n=40,successes=sum(r["success"] for r in rows),scored=len(rows),calls=len(ledger),
        tokens=total["tokens_or_reserved"],role_counts=dict(Counter(r["role"] for r in ledger)),
        cases_with_notes=sum(bool(r["events"]) for r in rows),per_task=rows,actual_cost_cny=None,
        sdk_replay_verified=True,protocol=run.sha(run.OUT/"PROTOCOL.json"),receipts=run.sha(run.OUT/arm/"RECEIPTS_HASHED.json")))
    print(arm,sum(r["success"] for r in rows),"/ 40;",len(ledger),"individual provider returns verified.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=run.ARMS)
    p.add_argument("--index",type=int)
    a=p.parse_args()
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline audit")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline audit")):
        audit(a.arm,a.index)
