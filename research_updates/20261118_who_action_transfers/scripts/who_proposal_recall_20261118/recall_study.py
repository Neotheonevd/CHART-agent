"""Freeze, predict, reopen and officially score source-triggered proposal changes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from unittest.mock import patch

import proposal_entry as p
from physical_proposals import ProposalSources,ROOT as PHYSICAL
import wire_audit

s,e,io=p.previous,p.e,p.io
ROOT=s.ROOT
OUT=ROOT/"runs/who_proposal_recall184_20261118_01"
sha,load,save=s.sha,s.load,s.save


def pins():
    files=[*p.HERE.glob("*.py"),Path(p.evidence.__file__)]
    return {f.relative_to(ROOT).as_posix():sha(f) for f in files}


def prepare():
    rows=s.verify()
    prior=load(s.OUT/"AUDIT.json")
    assert len(rows)==184 and prior["passed"] and prior["predictions_sha256"]==sha(s.OUT/"PREDICTIONS.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(code=pins(),cohort=sha(p.b.entry.p.COHORT),prior=prior["predictions_sha256"],
        prior_audit=sha(s.OUT/"AUDIT.json"),physical_audit=sha(PHYSICAL/"OFFLINE_AUDIT.json"),n=len(rows),arms=list(p.ARMS),
        hypothesis="An attribution reason or a later correction can point to original evidence at a rival step that the compressed "
                   "proposer never saw at that step. Reopen or expand only when this original material can actually enter the prompt.",
        primary="source_guided against retained80. Use a location that is unique in the relevant earlier trajectory and absent "
                "from that event's visible excerpts, excluding task/reference language. A correction must occur later than its source. "
                "Register an extra switch only with a validated Reader direction and exact overlapping source quote.",
        model="deepseek-flash, no thinking; original 1024-token initial query; at most three post-seed calls, 2048-token native slots, "
              "200000 post-seed used plus reserved token limit, 100000-token per expanded proposal reservation limit.",
        contrasts="Keep route and final facts reviewer but suppress additional windows; disallow reopening; remove source admission; "
                  "expand every eligible proposal; train routing from independently source-supported nominations. Untriggered cases use "
                  "the same retained policy. On triggered paths both compact and expanded conditions use the original fact-based final reviewer.",
        learning="48 predesignated calibration cases compare two observed nomination contracts with original-source marks. One vote per case "
                 "if exactly one differs in its source agreement. Use compact only at a two-vote net advantage; freeze before remaining 136. "
                 "Source-guided prior throughout calibration. Record supplemental calibration charges.",
        exposure="All 184 public cases have previously been used for research. The prior after-score diagnostic counted 13 final pairs containing "
                 "the answer among 104 joint misses. No official correctness is used to select cases, routes, candidates, thresholds or witnesses. "
                 "Freeze all predictions before computing any new official scores or coverage.",
        accounting="Resolve by full request hash, physical receipt identity and response bytes; report actual usage, no new paid calls. "
                   "A missing archived reply is an unsupported evaluation, never a substitute reply or a zero-scored exclusion."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    m=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and pins()==m["code"]
    assert m["cohort"]==sha(p.b.entry.p.COHORT) and m["prior"]==sha(s.OUT/"PREDICTIONS.json")
    assert m["prior_audit"]==sha(s.OUT/"AUDIT.json") and m["physical_audit"]==sha(PHYSICAL/"OFFLINE_AUDIT.json")
    return s.verify()


def cal_case(row,public,source):
    seed_req=io.Request.build("seed",io.public_messages(public,row["group"],"seed"))
    first=io.Session(source)
    wire=first.ask(seed_req)
    seed=e.executable_seed(wire,public)
    sample=dict(case=row["case"],group="none",supported=[],expanded=None,compact=None)
    fees={"seed":wire.charge}
    if not seed:
        return sample,fees
    plan=p.plan_for(row["case"],public,seed)
    sample.update(group=plan.group,supported=sorted({m.step for m in plan.marks}))
    for contract,req_data in (("compact",plan.ordinary),("expanded",plan.expanded)):
        req=io.Request.build("before",req_data)
        same=req.key==fees.get("compact",{}).get("request")
        spent=fees.get("compact",{}).get("tokens",0)
        if not same and req.reserve+spent>io.POST_TOKENS:
            sample["budget_stop"]=contract
            break
        if same:
            fees[contract]=fees["compact"]
            sample[contract]=sample["compact"]
            continue
        session=first if contract=="compact" else io.Session(source)
        if session is not first:
            assert session.ask(seed_req).raw_sha256==wire.raw_sha256
        reply=session.ask(req)
        fees[contract]=reply.charge
        step=(reply.parsed or {}).get("alternative_step")
        if type(step) is int and 0<=step<len(public["history"]) and step!=seed["step"]:
            sample[contract]=step
    return sample,fees


def calibrate(rows,source):
    examples,fees=[],{}
    for row in rows:
        if row["phase"]=="calibration":
            example,fee=cal_case(row,s.public_case(row),source)
            examples.append(example)
            fees[row["case"]]=fee
    assert len(examples)==48
    return dict(examples=examples,charges=fees,state=p.evidence.learn(examples))


def run(row,public,folder,source,arm,state):
    table=state if arm=="learned" and row["phase"]=="evaluation" else None
    return p.run_case(row["case"],row["group"],row["filename"],public,folder,source,arm,table)


def predict():
    rows=verify()
    with s.offline(), tempfile.TemporaryDirectory(dir=OUT) as tmp:
        scratch=Path(tmp)
        source=ProposalSources()
        cal=calibrate(rows,source)
        save(OUT/"CALIBRATION.json",cal)
        save(OUT/"STATE_FROZEN.json",dict(calibration_sha256=sha(OUT/"CALIBRATION.json"),state_sha256=e.core.digest(cal["state"])))
        records=[]
        for row in rows:
            public=s.public_case(row)
            arms={a:run(row,public,scratch/row["case"]/a,source,a,cal["state"]) for a in p.ARMS}
            records.append(dict(case=row["case"],group=row["group"],phase=row["phase"],base=arms["retained80"]["decision"],arms=arms))
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json","CALIBRATION.json","STATE_FROZEN.json")})
        print("Sealed 184 cases.")


def frozen():
    assert all(sha(OUT/n)==digest for n,digest in load(OUT/"PREDICTIONS_FROZEN.json").items())
    return load(OUT/"PREDICTIONS.json")


def verify_marks(row,public,record,seed):
    events=public["history"]
    for mark in record["marks"]:
        i=mark["step"]
        phrase=events[i]["content"][mark["start"]:mark["end"]]
        assert phrase and p.evidence.fingerprint(phrase)==mark["sha256"]
        observer=mark["observer"]
        text=seed["reason"] if observer is None else events[observer]["content"]
        quote=text[mark["observation_start"]:mark["observation_end"]]
        assert p.evidence.fingerprint(quote)==mark["observation_sha256"]
        if observer is not None:
            assert observer>i
    for key in ("source_citation","citation"):
        mark=record[key]
        if mark:
            snippet=events[mark["step"]]["content"][mark["start"]:mark["end"]]
            assert p.evidence.fingerprint(snippet)==mark["sha256"]


def audit():
    rows,records=verify(),frozen()
    prior=s.frozen()
    cal=load(OUT/"CALIBRATION.json")
    assert load(OUT/"STATE_FROZEN.json")==dict(calibration_sha256=sha(OUT/"CALIBRATION.json"),state_sha256=e.core.digest(cal["state"]))
    calls=Counter()
    with s.offline(), tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
        scratch=Path(tmp)
        src=ProposalSources()
        bank=wire_audit.PhysicalBytes(src)
        assert len(bank.table)==len(src.index)
        assert calibrate(rows,bank)==cal
        public_cases=[s.public_case(r) for r in rows]
        http=wire_audit.HTTPFixture(bank)
        library=e.http_library()
        p.prepare.cache_clear()
        with wire_audit.file_boundary():
            for row,public,r,old in zip(rows,public_cases,records,prior,strict=True):
                assert row["case"]==r["case"]==old["case"]
                path=scratch/row["case"]
                baseline=r["arms"]["retained80"]
                prev=old["arms"]["retained80"]
                assert all(baseline[k]==prev[k] for k in (*s.CHECK,"charges","seed_charge","native_charges","additional","native_status","review"))
                seed_req=io.Request.build("seed",io.public_messages(public,row["group"],"seed"))
                seed=e.executable_seed(io.Session(bank).ask(seed_req),public)
                for arm in p.ARMS:
                    result=r["arms"][arm]
                    verify_marks(row,public,result,seed)
                    assert len(result["charges"])<=3
                    used=0
                    for c in result["charges"]:
                        assert used+c["reserve"]<=io.POST_TOKENS and c["tokens"]<=c["reserve"]
                        used+=c["tokens"]
                    if arm=="source_guided":
                        before=len(http.sent)
                        durable=e.durable.AuditedExchange(path/"http",library,wire_audit.TEST_ENV)
                        with patch.dict(os.environ,{wire_audit.TEST_ENV:"offline-fixture-value"}),patch.object(urllib.request,"urlopen",http):
                            actual=run(row,public,path/"independent"/arm,durable,arm,cal["state"])
                        fees=[result["seed_charge"],*result["charges"]]
                        assert http.sent[before:]==[c["request"] for c in fees] and durable.submitted==len(fees)
                    else:
                        actual=run(row,public,path/"independent"/arm,bank,arm,cal["state"])
                    assert actual==result,(row["case"],arm)
                    calls[arm]+=1+len(actual["charges"])
    resources={}
    for a in p.ARMS:
        condition=[r["arms"][a] for r in records]
        resources[a]=dict(calls=calls[a],tokens=sum(v["seed_charge"]["tokens"]+sum(x["tokens"] for x in v["charges"]) for v in condition),
            proposal_routes=dict(Counter(v["proposal_route"] for v in condition)),reopened=sum(v["reopened"] for v in condition),
            source_admissions=sum(v["source_citation"] is not None for v in condition),changed=sum(v["decision"]!=r["base"] for v,r in zip(condition,records)))
    train={fee["request"]:fee["tokens"] for group in cal["charges"].values() for fee in group.values()}
    warm={fee["request"] for r in records if r["phase"]=="calibration" for fee in
          [r["arms"]["source_guided"]["seed_charge"],*r["arms"]["source_guided"]["charges"]]}
    save(OUT/"AUDIT.json",dict(n=len(rows),passed=True,exact_parent_ledgers=len(rows),separate_case_arms=len(rows)*len(p.ARMS),
        predictions_sha256=sha(OUT/"PREDICTIONS.json"),protocol_sha256=sha(OUT/"PROTOCOL.json"),resources=resources,
        physical_body_registry=len(bank.table),context_request_references=src.additional_lines,physical_context_receipts=src.proposal_journals,
        control_equal_to_retained=True,reconstructed_http_bodies=len(http.sent),network_sockets=0,physical_new_calls=0,
        new_cost_cny=0,historical_billed_cny=None,training=dict(unique_calls=len(train),tokens=sum(train.values()),
            additional_to_warmup=len(train.keys()-warm),additional_tokens=sum(train[k] for k in train.keys()-warm))))
    print("Verified all arms and original-source locations.")


def score():
    rows,records=verify(),frozen()
    audited=load(OUT/"AUDIT.json")
    assert audited["passed"] and audited["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    for r,old in zip(records,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"]==old["case"]
        r["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    arms=(*p.ARMS,"frozen76")
    data,gold,parser,scorer,summary=official.benchmark(OUT,rows,records,arms,"source_guided","frozen76")
    for group,part in summary.items():
        subset=[v for v in data.values() if group in ("all",v["phase"],v["group"])]
        part["vs_retained80"]={a:official.pairs(subset,a,"retained80") for a in p.ARMS}
    previous_misses={cid for cid,v in data.items() if not v["arms"]["retained80"]["joint"]}
    diag={}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        def hit(v,cid):
            return (v.get("predicted_agent"),v.get("predicted_step"))==tuple(gold[cid])
        for arm in p.ARMS:
            before,final=set(),set()
            for kind in ("incumbent","proposal"):
                decoded=official.exported(parser,Path(tmp),arm+"_"+kind,rows,{r["case"]:r["arms"][arm][kind] for r in records})
                for rec in records:
                    cid=rec["case"]
                    if hit(decoded[cid],cid):
                        before.add(cid)
                        if any(c["stage"]=="after" for c in rec["arms"][arm]["charges"]):
                            final.add(cid)
            diag[arm]=dict(correct_in_proposal_pool=sorted(before),correct_reached_final=sorted(final),
                           reached_final_among_retained_misses=sorted(final & previous_misses))
    ref=set(diag["retained80"]["reached_final_among_retained_misses"])
    assert len(ref)==13 and len(previous_misses)==104
    for v in diag.values():
        current=set(v["reached_final_among_retained_misses"])
        v.update(newly_covered_among_misses=sorted(current-ref),lost_coverage_among_misses=sorted(ref-current))
    save(OUT/"COVERAGE.json",dict(after_grading=True,retained_misses=len(previous_misses),arms=diag))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
        audit_sha256=sha(OUT/"AUDIT.json"),predictions_sha256=audited["predictions_sha256"],coverage_sha256=sha(OUT/"COVERAGE.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({arm:v["joint"] for arm,v in summary["all"]["arms"].items()})


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("phase",choices=("prepare","predict","audit","score"))
    {"prepare":prepare,"predict":predict,"audit":audit,"score":score}[cmd.parse_args().phase]()
