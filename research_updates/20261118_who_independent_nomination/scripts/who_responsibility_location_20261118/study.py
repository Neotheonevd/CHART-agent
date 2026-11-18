"""Reconcile retained attribution reasons with original action coordinates and calibrate on prior Reader receipts."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("locator_nomination_source",HERE.parent/"who_independent_nomination_20261118/study.py")
N=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=N
spec.loader.exec_module(N)
B,native,load,save,sha=N.B,N.native,N.load,N.save,N.sha
rule=importlib.import_module(N.rules_pkg.__name__+".responsibility_location")
OUT=B.PROJECT/"runs/who_responsibility_location184_20261118_01"
STRUCT=B.ARCHIVE/"runs/who_structured_full184_20261116_01"


def code_pins():
    paths=[*HERE.glob("*.py"),Path(rule.__file__),B.WORKTREE/"tests/test_responsibility_location.py"]
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in paths}


def public_rows():
    named={r["case"]:r for r in N.verify(N.OUT)}
    ordered=load(B.ROUTER/"PUBLIC_COHORT.json")
    rows=[named[r["case"]] for r in ordered]
    assert all(all(r[k]==v for k,v in ordered[i].items()) for i,r in enumerate(rows))
    assert [r["phase"] for r in rows]==["calibration"]*48+["evaluation"]*136
    return rows


def prepare(out):
    rows=public_rows()
    assert out.is_relative_to(B.PROJECT/"runs")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PUBLIC_COHORT.json",rows)
    protocol=dict(n=184,calibration=48,evaluation=136,code=code_pins(),
        source_code=N.pins(),parent_outcomes=sha(B.DEFAULT/"PREDICTIONS.json"),parent_plans=sha(B.DEFAULT/"PLANS.json"),
        cohort_sha256=sha(out/"PUBLIC_COHORT.json"),arms=list(rule.ARMS),
        method="Re-execute the compact terminal-routed parent. Only its retained executable seed can be revised. Compare the reported source step with every nonempty original step of the named actor. Evidence is restricted to the complete public history already in the structured seed request. The reported step can win a speaker correction or another turn can win a location correction.",
        retrieval="Use up to two initial sentences of the responsibility explanation with explicit step/turn numbers removed. One retriever matches original quotes, identifiers and distinctive four-token phrases unique among competing turns; count non-overlapping query spans. The other uses within-pool BM25, k1=1.2, b=0.75, requires a top score above 1.5 times the runner-up, and two distinguishing words within 200 characters. A conflict abstains.",
        comparison="For an already consistent actor/step, protect an original step with a strong quote. Require additional support for a move from the existing conditional proposer, a distinctive quoted literal, or two non-overlapping exact spans. Static policy requires the two retrievers to agree. Native ReadCheckpoint registers every actual correction.",
        experience="First48 use the static policy. Each calibration case can contribute one source-localization example from its actual verified Reader relation. For changed_input locate the producer; for own_decision locate the consumer. The source's registered actor is given, the Reader finding is the search query, and the frozen seed step is the comparison coordinate. Only after retrieval is the verified action step released to the update. It is a trace source label, not the benchmark responsibility annotation.",
        update="For each non-conflicting retriever signature count source-location wins/losses relative to preserving the seed step. On136 frozen evaluation cases, net +2 enables a signature, net -2 disables it; otherwise use the static rule. without_component_experience never uses the calibrated counts. single_signal_allowed allows either uncontested retriever. mismatch_only applies the learned method solely to actor/step inconsistencies.",
        resource="Identical frozen model inputs and responses, calls and tokens per case in every arm. Additional local comparisons across already displayed events and source registrations are counted separately. Original role/step annotation files are opened only after all predictions are sealed and independently replayed.",
        primary="Full Joint vs73 on all184; learned vs without_component_experience on136; report corrections, source types, cost and all gains/losses. Public development and historical model calls.",new_calls=0)
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})


def verify(out):
    p=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"]==code_pins() and p["source_code"]==N.pins()
    assert p["parent_plans"]==sha(B.DEFAULT/"PLANS.json") and p["parent_outcomes"]==sha(B.DEFAULT/"PREDICTIONS.json")
    rows=public_rows()
    assert p["cohort_sha256"]==sha(out/"PUBLIC_COHORT.json") and rows==load(out/"PUBLIC_COHORT.json")
    return rows


def visible_history(row,public,seed_entry):
    key="role" if row["group"]=="Hand-Crafted" else "name"
    file=STRUCT/row["case"]/"REQUEST.json"
    assert sha(file)==seed_entry["request_sha256"]
    wire=load(file)["messages"][1]["content"]
    block="\n".join(f"[Step {i}] {e.get(key,'Unknown Agent')}: {e.get('content','')}" for i,e in enumerate(public["history"]))
    assert block and block in wire
    return [dict(speaker=native.flow.norm_name(e.get(key) or "Unknown Agent"),content=e["content"]) for e in public["history"]]


def calibrate(row,archive,ref,history,seed,state):
    prefix={c["stage"]:c for c in ref["charges"]}
    if "after" not in prefix:
        return dict(status="no_valid_reader")
    folder=B.FACTS/"cases"/row["case"]/"route_parent"/"judge"
    request=load(folder/"REQUEST.json")
    assert native.digest(archive.provider.prepare(request)[0])==prefix["judge"]["request"]
    packet=json.loads(request["messages"][1]["content"])
    raw=load(folder/"RESULT.json")
    group,=packet["read_groups"]
    receipt,status=native.flow.verify_receipt(raw.get(group),packet["candidate_steps"],packet["common_sources"],packet["read_groups"][group])
    if status!="verified" or not receipt or receipt["relation"] not in ("changed_input","own_decision"):
        return dict(status="no_positive_action")
    role="producer" if receipt["relation"]=="changed_input" else "consumer"
    handle=receipt[role]
    source={**packet["common_sources"],**packet["read_groups"][group]}[handle]
    assert receipt[role+"_quote"] in source["text"] and source["text"] in history[source["step"]]["content"]
    assert source["speaker"]==history[source["step"]]["speaker"]
    result=rule.locate(history,seed["step"],source["speaker"],receipt["finding"])
    before=native.digest(state)
    rule.observe(state,result,seed["step"],source["step"])
    return dict(status="source_action",role=role,query_sha256=native.digest(receipt["finding"]),
                actual_source=source["step"],seed_step=seed["step"],signature=result["signature"],
                proposed=result["candidate"],changed_state=native.digest(state)!=before)


def run(out,audit=False):
    rows=verify(out)
    if audit:
        for name,pin in load(out/"PREDICTIONS_FROZEN.json").items():
            assert sha(out/name)==pin
        earlier=load(out/"PREDICTIONS.json")
    else:
        (out/"STARTED.json").open("x",encoding="utf-8").close()
    archive=B.Archive()
    plans={r["case"]:r["plan"] for r in load(B.DEFAULT/"PLANS.json")}
    old={r["case"]:r["arms"]["terminal_routed"] for r in load(B.DEFAULT/"PREDICTIONS.json")}
    state=rule.initial()
    trained=None
    results=[]
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=out) as temp:
        for key in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline study")))
        for i,row in enumerate(rows):
            cid=row["case"]
            training=row["phase"]=="calibration"
            if not training and trained is None:
                assert len(results)==48
                trained=deepcopy(state)
                frozen=dict(state=trained,calibration_n=48,calibration_cases_sha256=native.digest([r["case"] for r in results]))
                if audit:
                    assert frozen==load(out/"TRAINED_COMPONENT.json")
                else:
                    save(out/"TRAINED_COMPONENT.json",frozen)
            if trained is not None:
                assert state==trained
            public,seed,cost=archive.seed(row)
            history=visible_history(row,public,archive.seeds[cid])
            parent=B.solve(archive,Path(temp)/cid,row,public,seed,"terminal_routed",plans[cid])
            parent.pop("plan")
            assert parent==old[cid]
            record=dict(case=cid,phase=row["phase"],seed_charge=cost,parent=parent,before=native.digest(state),
                        eligible=False,located=None,proposal=None,actors_match=None,feedback=None)
            arms={arm:dict(decision=parent["decision"],status=parent["status"],citation=None) for arm in rule.ARMS}
            d=parent["decision"]
            if d and d==N.project(seed) and parent["status"]!="committed":
                actor,anchor=d["agent"],d["step"]
                same=history[anchor]["speaker"]==actor
                location=rule.locate(history,anchor,actor,seed["reason"])
                step=location["candidate"]
                proposal=None
                if plans[cid]:
                    before=load(B.FACTS/"cases"/cid/"route_parent/before/RESULT.json")
                    p=before["alternative_step"]
                    proposal=dict(step=p,agent=history[p]["speaker"])
                target=None if step is None else dict(step=step,agent=history[step]["speaker"])
                record.update(eligible=True,located=location,projection=target,actors_match=same,proposal=proposal)
                commit_result=None
                for arm in rule.ARMS:
                    if not rule.choose(arm,location,anchor,same,proposal==target,state,not training):
                        continue
                    if commit_result is None:
                        bound,original,_,_=native.bootstrap(cid,public,seed)
                        span=location["profile"]["span"]
                        text=original[step]["content"][span["start"]:span["end"]]
                        reason=(f"The retained hypothesis describes this action: {rule.lead(seed['reason'])} "
                                f"The matching original turn is {step}, recorded speaker {target['agent']}, with source excerpt {text!r}.")
                        commit_result=N.commit(bound,original,target,span,reason)
                    revised,status,citation=commit_result
                    arms[arm]=dict(decision=revised or d,status=status,citation=citation)
            record["arms"]=arms
            if training and not row["invalid_frozen_seed"]:
                record["feedback"]=calibrate(row,archive,parent,history,seed,state)
            record["after"]=native.digest(state)
            if not training:
                assert state==trained
            if audit:
                assert record==earlier[i],cid
            results.append(record)
    if not audit:
        save(out/"PREDICTIONS.json",results)
        save(out/"PREDICTIONS_FROZEN.json",{n:sha(out/n) for n in ("PROTOCOL.json","TRAINED_COMPONENT.json","PREDICTIONS.json")})
        print(json.dumps(dict(sealed=True,n=len(results),learned=trained)))
    else:
        report=dict(passed=True,exact_reference_paths=184,case_arm_decisions=len(rows)*len(rule.ARMS),
            grounded_full_seed_transcripts=184,eligible_retained_seeds=sum(r["eligible"] for r in results),
            matched_speaker=sum(r["actors_match"] is True for r in results),actual_registered_source_updates={
                a:sum(r["arms"][a]["citation"] is not None for r in results) for a in rule.ARMS},
            calibration_status=dict(Counter((r["feedback"] or {}).get("status","invalid_seed") for r in results[:48])),
            evaluation_updates=0,train_state=trained,additional_candidate_turns_examined=sum((r["located"] or {}).get("candidates",0) for r in results),
            additional_candidate_characters=sum((r["located"] or {}).get("characters",0) for r in results),
            calls=sum(1+len(r["parent"]["charges"]) for r in results),
            tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["parent"]["charges"]) for r in results),
            protocol_sha256=sha(out/"PROTOCOL.json"),predictions_sha256=sha(out/"PREDICTIONS.json"),
            new_paid_calls=0,unknown_requests=0)
        save(out/"OFFLINE_AUDIT.json",report)
        print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("prepare","run","audit"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    if args.phase=="prepare":
        prepare(args.out.resolve())
    else:
        run(args.out.resolve(),args.phase=="audit")
