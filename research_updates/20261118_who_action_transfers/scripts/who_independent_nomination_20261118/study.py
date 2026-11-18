"""Evaluate independent nomination through the real proposer, wire receipts and native commit."""
import argparse
import ast
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("nomination_native_source",HERE.parent/"who_outcome_review_20261118/study.py")
B=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=B
spec.loader.exec_module(B)
native,load,save,sha=B.native,B.load,B.save,B.sha
# The historical solver imports its own draft_rsi package. Keep the new independent
# worktree rules in a distinct package so neither source version shadows the other.
rules_pkg=ModuleType("independent_worktree_rules")
rules_pkg.__path__=[str(B.WORKTREE/"draft_rsi")]
sys.modules[rules_pkg.__name__]=rules_pkg
rules=importlib.import_module(rules_pkg.__name__+".independent_nomination")
SOURCE={v:B.ARCHIVE/f"runs/who_{name}_full184_20261116_01" for v,name in (("indexed","indexed"),("original","official"))}
OUT=B.PROJECT/"runs/who_independent_nomination184_20261118_01"
POLICY_ID=native.digest({"independent_nomination":"v1","source":sha(Path(rules.__file__))})


def pins():
    paths=[*HERE.glob("*.py"),Path(rules.__file__),B.WORKTREE/"draft_rsi/outcome_review.py",
           B.WORKTREE/"tests/test_independent_nomination.py",B.HERE/"study.py"]
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in paths}


def source_pins():
    rows=B.verify(B.DEFAULT)
    assert load(B.DEFAULT/"DONE.json")["audit_sha256"]==sha(B.DEFAULT/"OFFLINE_AUDIT.json")
    pins={}
    for folder in SOURCE.values():
        p=load(folder/"PROTOCOL.json")
        assert native.digest(p)==load(folder/"PROTOCOL_FROZEN.json")["sha256"] and p["n"]==184
        assert p["cohort_sha256"]==sha(folder/"COHORT.json")
        snap=folder/"code_snapshot"
        for name,d in p["code"].items():
            assert sha(snap/name)==d
        for name in ("COHORT.json","PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS_FROZEN.json"):
            path=folder/name
            pins[path.relative_to(B.ARCHIVE).as_posix()]=sha(path)
    return rows,pins


def prepare(out):
    rows,sources=source_pins()
    assert out.is_relative_to(B.PROJECT/"runs")
    official={r["case"]:r for r in load(SOURCE["indexed"]/"COHORT.json")}
    public=[{**r,"group":official[r["case"]]["group"],"filename":official[r["case"]]["filename"]} for r in rows]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PUBLIC_COHORT.json",public)
    protocol=dict(n=184,code=pins(),sources=sources,cohort=sha(out/"PUBLIC_COHORT.json"),
        terminal_plan_sha256=sha(B.DEFAULT/"PLANS.json"),reference_scores_sha256=sha(B.DEFAULT/"SCORES.json"),
        arms=list(rules.ARMS),independent_model="deepseek-flash; plain text, thinking disabled, omitted temperature, output1024",
        conditional_model="deepseek-flash; JSON, thinking disabled, temperature0, output2048",
        scope="All184 previously exposed public cases. A single complete invalid frozen seed stays unresolved.",
        design="First replay the compact conditional proposer. Then independently regenerate the official numbered full-trajectory request. If its registered agent+step differs from both seed and proposal, attempt the unnumbered original official query as a second independent witness. Neither plain-text request sees the seed or the conditional proposal.",
        decision="Adopt the independent nomination only if the conditional proposal or the separately obtained original-text nomination agrees on the registered agent and step, and at least one agreeing rationale has a quoted source span, distinctive identifier, or four-token phrase at that exact event. Submit the actual source span via native ReadCheckpoint; otherwise retain the seed.",
        removals="without_new_candidate only accepts an agreement with the conditional proposal; without_action_evidence still registers a neutral displayed event span but drops the rationale-overlap test; without_corroboration accepts a single source-linked independent nomination. All four use exactly the same acquisition schedule and charges.",
        budget="One inherited seed, at most three post-seed calls, at most 200000 post-seed tokens with conservative reservation before every query. When the numbered full trace does not fit, use the frozen compact terminal-review path with its identical already charged proposer. Skip an unaffordable unnumbered witness. Never consume a cached answer to an unadmitted request.",
        primary="Full Joint on184 vs the 73/184 compact terminal-review reference and paired component removals. Also report prior136 evaluation split, cost including seeds, source binding and candidate-set coverage. Pool coverage is a post-label diagnostic upper bound, never an inference rule.",
        sampling="Exact historical responses, not independent new random samples. Protocol differences between source methods reported.",new_api_calls=0,actual_historical_cost_cny=None)
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})


def verify(out):
    p=load(out/"PROTOCOL.json")
    rows,sources=source_pins()
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["sources"]==sources and p["code"]==pins() and p["cohort"]==sha(out/"PUBLIC_COHORT.json")
    assert p["terminal_plan_sha256"]==sha(B.DEFAULT/"PLANS.json")
    assert p["reference_scores_sha256"]==sha(B.DEFAULT/"SCORES.json")
    approved=load(out/"PUBLIC_COHORT.json")
    assert [r["case"] for r in approved]==[r["case"] for r in rows]
    return approved


def committed_functions(path, names, scope):
    source=ast.parse(path.read_text(encoding="utf-8"))
    nodes=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),scope)
    return scope


class PlainArchive:
    def __init__(self, view):
        self.view=view
        self.root=SOURCE[view]
        self.rows={r["case"]:r for r in load(self.root/"COHORT.json")}
        snap=self.root/"code_snapshot"
        names=["original_request","original_parser"]
        if view=="indexed":
            names.append("numbered_request")
        self.functions=committed_functions(snap/"run_official.py",names,dict(ast=ast,copy=copy,os=os,
            UTILS=snap/"utils.py",SCORER=snap/"evaluate.py",reject_gold=native.reject_gold,
            importlib=importlib,io=io,redirect_stdout=redirect_stdout))
        tree=ast.parse((snap/"audited_transport.py").read_text(encoding="utf-8"))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="HTTPDiagnosisProvider")
        prep=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="prepare")
        ns={"canonical":native.canonical}
        exec(compile(ast.Module(body=[prep],type_ignores=[]),str(snap/"audited_transport.py"),"exec"),ns)
        self.prepare=ns["prepare"]
        self.ctx=SimpleNamespace(config=SimpleNamespace(model="deepseek-flash",max_output_tokens=1024,
                                response_mode="plain_text",deepseek_thinking_disabled=True))
        frozen=load(self.root/"PREDICTIONS_FROZEN.json")
        assert native.digest(frozen["predictions"])==frozen["sha256"]
        self.predictions={p["case"]:p for p in frozen["predictions"]}

    def request(self, row, public):
        cid=row["case"]
        meta=self.rows[cid]
        folder=self.root/cid
        assert meta["filename"]==row["filename"] and meta["group"]==row["group"]
        assert sha(folder/"PUBLIC.json")==meta["public_sha256"] and load(folder/"PUBLIC.json")==public
        name="numbered_request" if self.view=="indexed" else "original_request"
        req=self.functions[name](public,row["group"]=="Hand-Crafted")
        assert sha(folder/"REQUEST.json")==meta["request_sha256"] and req==load(folder/"REQUEST.json")
        body,reserve=self.prepare(self.ctx,req)
        key=native.digest(body)
        assert key==meta["wire_request_hash"] and reserve==meta["input_byte_reservation"]
        assert body["thinking"]=={"type":"disabled"} and "temperature" not in body and body["max_tokens"]==1024
        return body,reserve,key

    def receive(self,row,request,cards):
        cid=row["case"]
        folder=self.root/cid
        body,reserve,key=request
        archived=self.predictions[cid]
        assert archived==load(folder/"PREDICTION.json") and archived["request_hash"]==key
        cached=load(folder/"CACHE.json") if archived["cached"] else None
        journal=Path(cached["source"]) if cached else folder/"api.json"
        assert journal.resolve().is_relative_to(B.ARCHIVE/"runs")
        ledger=load(journal)
        receipt,=ledger["receipts"]
        assert ledger["calls"]==1 and not ledger["unknown_reserved_tokens"] and receipt["status"]=="COMPLETE"
        assert not receipt.get("budget_overrun") and not receipt["automatic_retry"]
        assert self.prepare(self.ctx,load(journal.parent/"REQUEST.json"))==(body,reserve)
        assert receipt["request_hash"]==key and receipt["reserved_tokens"]==reserve
        wirefile=journal.parent/receipt["wire_response_file"]
        assert sha(wirefile)==receipt["response_sha256"]
        wire=load(wirefile)
        assert wire["model"]==receipt["response_model"]=="deepseek-flash" and wire["id"]==receipt["response_id"]
        assert wire["usage"]==receipt["usage"] and wire["usage"]["total_tokens"]==ledger["used_tokens"]<=reserve
        content=wire["choices"][0]["message"]["content"].strip()
        assert native.digest({"text":content})==receipt["parsed_response_hash"]==archived["parsed_response_hash"]
        assert load(folder/"RESULT.json")=={"text":content}
        if cached:
            assert cached["request_hash"]==key and cached["logical_tokens"]==ledger["used_tokens"]
        parsed=self.functions["original_parser"](content,row["filename"])
        assert parsed==archived["parsed"]
        nomination=rules.register(parsed,cards)
        status="registered" if nomination else ("unregistered" if parsed else "unparsed")
        charge=dict(stage=self.view,request=key,response=receipt["response_sha256"],reserve=reserve,tokens=ledger["used_tokens"])
        return nomination,rules.rationale(content),status,charge


class NominationReady(Exception):
    def __init__(self, fact):
        self.fact=copy.deepcopy(fact)


class CaptureTrial(native.FixedTrial):
    def plans(self,fact):
        # The real proposer has validated the alternative, before spending either directed lookup.
        raise NominationReady(fact)


def conditional(archive,path,row,bound,history,packet,cards):
    gate=B.RecordedGate(archive,row["case"],True)
    case=native.flow.StateFlowCase(gate,bound,history,True)
    proposal=fact=None
    try:
        case.solve(path,CaptureTrial(),packet,cards)
    except NominationReady as ready:
        fact=ready.fact
        step=fact["alternative"]
        proposal={"agent":cards[step]["recorded_speaker"],"step":step}
    assert len(gate.charges)==1 and gate.charges[0]["stage"]=="before"
    return proposal,fact,gate.charges[0]


def commit(bound,history,target,action,reason):
    step=target["step"]
    source=history[step]["content"]
    start,end=action["start"],action["end"]
    assert 0<=start<end<=len(source) and end-start<=220
    if not reason.strip():
        return None,"missing_rationale",None
    solver=native.flow.StateFlowCase(None,bound,history,True)
    solver.policy_hash=POLICY_ID
    solver.status="switch_requested"
    solver.sources={"nomination":{"step":step,"speaker":target["agent"],"text":source[start:end]}}
    solver.paths={"alternative":{"chain":["nomination"],"reason":reason},"reason":reason}
    value=solver.commit()
    if solver.status!="committed":
        return None,solver.status,None
    assert value["agent"]==target["agent"] and value["step"]==step and value["selected_event"]["quote"]==source[start:end]
    return target,"committed",dict(**action,step=step,agent=target["agent"],
                                  sha256=hashlib.sha256(source[start:end].encode()).hexdigest())


def fits(charges, reserve):
    return len(charges)<3 and sum(c["tokens"] for c in charges)+reserve<=200000


def project(decision):
    return {k:decision[k] for k in ("agent","step")} if decision else None


def case_run(row,archive,plain,plans,path,write_choice):
    cid=row["case"]
    public,seed,seed_cost=archive.seed(row)
    original=project(seed)
    record=dict(case=cid,phase=row["phase"],seed=original,seed_charge=seed_cost,proposal=None,indexed=None,
                unnumbered=None,charges=[],indexed_status="not_requested",unnumbered_status="not_requested",
                primary_evidence=None,support_evidence=None)
    arms={arm:dict(decision=original,status="retained",citation=None) for arm in rules.ARMS}
    record["arms"]=arms
    if row["invalid_frozen_seed"]:
        record["mode"]="invalid_seed"
        write_choice(dict(case=cid,mode="invalid_seed",unregistered_seed=True))
        return record
    bound,history,packet,cards=native.bootstrap(cid,public,seed)
    proposal,fact,charge=conditional(archive,path/"conditional",row,bound,history,packet,cards)
    charges=record["charges"]
    charges.append(charge)
    record["proposal"]=proposal
    request=plain["indexed"].request(row,public)
    record["indexed_reserve"]=request[1]
    if not fits(charges,request[1]):
        write_choice(dict(case=cid,mode="compact_budget_fallback",indexed_request=request[2],indexed_reserve=request[1],prefix=charges.copy()))
        prior=B.solve(archive,path/"fallback",row,public,seed,"terminal_routed",plans[cid])
        assert prior["charges"][0]==charge
        record.update(mode="compact_budget_fallback",indexed_status="not_admitted",charges=prior["charges"])
        record["arms"]={a:dict(decision=prior["decision"],status="fallback_"+prior["status"],citation=None) for a in rules.ARMS}
        return record
    nomination,explanation,status,charge=plain["indexed"].receive(row,request,cards)
    charges.append(charge)
    record.update(mode="independent",indexed=nomination,indexed_status=status)
    third=nomination is not None and nomination!=original and nomination!=proposal
    other_request=plain["original"].request(row,public) if third else None
    admit=bool(third and fits(charges,other_request[1]))
    pre=dict(case=cid,mode="independent",seed=original,proposal=proposal,indexed=nomination,third=third,
             admit_unnumbered=admit,unnumbered_request=other_request[2] if other_request else None,
             unnumbered_reserve=other_request[1] if other_request else None,prefix=charges.copy())
    write_choice(pre)
    other=other_reason=None
    if third:
        record["unnumbered_reserve"]=other_request[1]
        if admit:
            other,other_reason,status,charge=plain["original"].receive(row,other_request,cards)
            charges.append(charge)
            record.update(unnumbered=other,unnumbered_status=status)
        else:
            record["unnumbered_status"]="not_admitted"
    if nomination is None or nomination==original:
        return record
    event=history[nomination["step"]]["content"]
    primary=rules.witness(event,explanation)
    supporting=support=None
    if nomination==proposal:
        supporting=fact["hypothesis"]
        support=rules.witness(event,supporting,fact["search_term"])
    elif nomination==other:
        supporting=other_reason
        support=rules.witness(event,supporting)
    record.update(primary_evidence=primary,support_evidence=support)
    for arm in rules.ARMS:
        selected=rules.selection(arm,original,nomination,proposal,other,primary,support)
        if selected=="retain":
            continue
        if selected=="primary_witness":
            action,reason=primary,explanation
        elif selected=="support_witness":
            action,reason=support,supporting
        else:
            if not event.strip():
                arms[arm]["status"]="empty_original_event"
                continue
            start=len(event)-len(event.lstrip())
            action=dict(start=start,end=min(len(event),start+220),kind="registered_event")
            reason=explanation or supporting or ""
        confirmed,status,citation=commit(bound,history,nomination,action,reason)
        arms[arm]=dict(decision=confirmed or original,status=status,citation=citation)
    return record


def run(out, audit=False):
    rows=verify(out)
    if audit:
        for name,pin in load(out/"PREDICTIONS_FROZEN.json").items():
            assert sha(out/name)==pin
        old=load(out/"PREDICTIONS.json")
    else:
        with (out/"STARTED.json").open("x",encoding="utf-8") as f:
            json.dump({"pid":os.getpid(),"protocol":sha(out/"PROTOCOL.json")},f)
    archive=B.Archive()
    plain={v:PlainArchive(v) for v in SOURCE}
    plans={r["case"]:r["plan"] for r in load(B.DEFAULT/"PLANS.json")}
    records=[]
    with ExitStack() as guard, tempfile.TemporaryDirectory(dir=out) as scratch:
        for name in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Offline study")))
        for ix,row in enumerate(rows):
            prefile=out/"choices"/row["case"]/"PRE_WITNESS.json"
            def write_choice(pre):
                if audit:
                    assert pre==load(prefile)
                else:
                    save(prefile,pre)
            record=case_run(row,archive,plain,plans,Path(scratch)/row["case"],write_choice)
            record["pre_witness_sha256"]=sha(prefile)
            charges=record["charges"]
            assert all(fits(charges[:i],charge["reserve"]) and 0<charge["tokens"]<=charge["reserve"]
                       for i,charge in enumerate(charges))
            if audit:
                assert record==old[ix],row["case"]
            records.append(record)
    if audit:
        report=dict(passed=True,exact_cases=len(records),exact_four_arm_paths=len(records)*len(rules.ARMS),
            called={k:sum(any(c["stage"]==k for c in r["charges"]) for r in records) for k in ("before","indexed","original","judge","after")},
            unique_post_seed_wires=len({c["response"] for r in records for c in r["charges"]}),
            calls_including_seeds=sum(1+len(r["charges"]) for r in records),
            tokens_including_seeds=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in records),
            predictions_sha256=sha(out/"PREDICTIONS.json"), protocol_sha256=sha(out/"PROTOCOL.json"),new_calls=0,unknown_requests=0)
        save(out/"OFFLINE_AUDIT.json",report)
        print(json.dumps(report))
    else:
        save(out/"PREDICTIONS.json",records)
        save(out/"PREDICTIONS_FROZEN.json",{name:sha(out/name) for name in ("PROTOCOL.json","PREDICTIONS.json","PUBLIC_COHORT.json")})
        print(json.dumps(dict(sealed=True,n=len(records))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("prepare","run","audit"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    if args.phase=="prepare":
        prepare(args.out.resolve())
    else:
        run(args.out.resolve(),args.phase=="audit")
