"""Ablate the handoff acceptance rules and the effect of reopening at exactly the same model outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_reopened_review_20261118"))
import followup as f

s,p,e,u=f.s,f.p,f.e,f.u
sha,load,save=s.sha,s.load,s.save
OUT=s.ROOT/"runs/who_reopened_same_wire184_20261118_01"
ARMS=("strict81","without_preserved_veto","without_handoff_confirmation","without_both_vetoes","no_review_update")


class Capture:
    def __init__(self,exchange):
        self.exchange=exchange
        self.frames={}

    def __call__(self,n,req):
        raw=self.exchange(n,req)
        assert req.stage not in self.frames
        self.frames[req.stage]=(req,raw)
        return raw

    def initial_only(self,n,req):
        if n!=0 or req.stage!="seed" or req.key!=self.frames["seed"][0].key:
            raise ValueError("The original answer cannot be produced from the common initial query alone")
        return self.frames["seed"][1]


class Exhausted:
    def wire(self,row,seed,fee):
        assert seed and fee
        return None
    def read(self,row,public,cards,prior):
        assert len(prior)==3
        return [],[],[]


def final_decision(row,public,seed,value,v):
    c=row["case"]
    own=e.owned_choice(c,public,seed,value)
    obs=p.b.entry.decide(c,public,seed,{"decision":own},p.b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=p.b.parent.decide(c,public,seed,obs,["phase_aware"])["phase_aware"]["decision"]
    answer,additional,_=e.retained.decide(row,public,seed,base,v["charges"],v["seed_charge"],Exhausted(),"early_repair")
    assert not additional
    return answer["decision"]


def alternative(row,public,seed,payload,raw,release_preserved,release_unverified):
    flow=e.native.flow
    receipt=payload["reader_receipt"]
    pair=payload["candidate_steps"]
    sources=payload["source_windows"]
    paths,status=flow.decide_facts(raw,pair,receipt,sources,seed,True)
    if status not in ("incumbent_constraint_preserved","handoff_unverified"):
        return None,status
    handoff=receipt.get("handoff",{}).get("status")
    if (handoff=="preserved" and not release_preserved) or (
            raw["incumbent_status"]=="responsibility_displaced" and handoff not in flow.DISPLACES and not release_unverified):
        return None,status
    claim=raw.get("incumbent_claim")
    if not flow.nonempty_text(claim,300) or claim not in seed["reason"]:
        return None,"unbound_incumbent_claim"
    ids={side:{k for k,v in sources.items() if v["step"]==step} for side,step in pair.items()}
    ids["use"]={receipt[k] for k in ("producer","consumer","boundary") if k in receipt}
    handles={side:flow.bound_span(raw,side,sources,ids[side]) for side in ("incumbent","alternative","use")}
    if not all(handles.values()) or not flow.nonempty_text(raw.get("reason")):
        return None,"unbound_judgment"
    bound,history,_,_=e.native.bootstrap(row["case"],public,seed)
    solver=flow.StateFlowCase(None,bound,history,True)
    solver.policy_hash=e.native.FixedTrial.active_hash
    solver.status="switch_requested"
    solver.sources=sources
    solver.paths=dict(alternative=dict(chain=[handles["alternative"]],reason=raw["reason"]),
        reason=raw["reason"],incumbent_claim=claim,incumbent_span=handles["incumbent"],use_span=handles["use"],
        finding=raw["incumbent_status"])
    choice=solver.commit()
    if solver.status!="committed":
        return None,solver.status
    return {k:choice[k] for k in ("agent","step")},"committed_after_gate_removal"


def run(row,public,folder,bank,arms):
    trace=Capture(bank)
    full=u.run(row,public,folder/"full",trace,"reopen_expanded")
    first=u.io.Session(trace.initial_only).ask(trace.frames["seed"][0])
    seed=e.executable_seed(first,public)
    rest={}
    for arm in arms:
        choice,status=full["decision"],"unchanged"
        if full["closed"] and arm=="no_review_update":
            base=e.run_case(row["case"],row["group"],row["filename"],public,folder/"held",trace.initial_only)
            assert base["charges"]==[]
            choice,status=base["decision"],"initial_policy"
        elif full["closed"] and arm not in ("strict81","no_review_update") and "after" in trace.frames:
            req,raw=trace.frames["after"]
            payload=json.loads(req.body["messages"][1]["content"])
            body=json.loads(raw)["choices"][0]["message"]["content"]
            try:
                decoded=json.loads(body)
            except ValueError:
                decoded=None
            candidate,status=alternative(row,public,seed,payload,decoded,
                arm in ("without_preserved_veto","without_both_vetoes"),arm in ("without_handoff_confirmation","without_both_vetoes"))
            if candidate is not None:
                choice=final_decision(row,public,seed,candidate,full)
        rest[arm]=dict(decision=choice,acceptance=status)
    billed=[full["seed_charge"],*full["charges"]]
    assert list(trace.frames)==["seed",*(c["stage"] for c in full["charges"])]
    assert [v[0].key for v in trace.frames.values()]==[c["request"] for c in billed]
    return dict(case=row["case"],group=row["group"],phase=row["phase"],arms=rest,base=full["decision"],charges=billed)


def prepare():
    rows=f.verify()
    assert len(rows)==184 and load(f.OUT/"DONE.json")["score_sha256"]==sha(f.OUT/"SCORES.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(code={Path(__file__).resolve().relative_to(s.ROOT).as_posix():sha(Path(__file__))},
        cohort=sha(p.b.entry.p.COHORT),prior_prediction_sha256=sha(f.OUT/"PREDICTIONS.json"),prior_score_sha256=sha(f.OUT/"SCORES.json"),
        arms=list(ARMS),n=184,primary="Strict reopening versus a control that consumes precisely the same 716 historical requests and "
        "then uses the original free answer on originally skipped cases. Separate surgical deletions of preserved-handoff veto and "
        "the positive displacement confirmation retain the registered Reader direction, incumbent claim, three original quotes and native commit.",
        exposure="Pre-registered after observing the 81/184 condition, 2 wins and 1 loss versus the economical 80/184 reference, "
        "and examples in which a correct proposal was rejected at a handoff gate. This is a follow-up diagnostic on the same development stream.",
        accounting="Each arm consumes the actual response and token usage for every identical wire body on the same case. The control with "
        "review updates disabled deliberately spends the same resources; its operational early-exit counterpart consumes fewer requests."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    meta=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert meta["code"]=={Path(__file__).resolve().relative_to(s.ROOT).as_posix():sha(Path(__file__))}
    assert meta["prior_prediction_sha256"]==sha(f.OUT/"PREDICTIONS.json") and meta["prior_score_sha256"]==sha(f.OUT/"SCORES.json")
    return f.verify()


def execute(audit):
    rows=verify()
    parent=load(f.OUT/"PREDICTIONS.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        held=load(OUT/"PREDICTIONS.json")
    with s.offline(),tempfile.TemporaryDirectory(dir=HERE) as tmp:
        src=f.parent.ProposalSources()
        bank=f.parent.wire_audit.PhysicalBytes(src) if audit else src
        publics=[s.public_case(r) for r in rows]
        records=[]
        from contextlib import nullcontext
        p.prepare.cache_clear()
        with (f.parent.wire_audit.file_boundary() if audit else nullcontext()):
            for i,(row,public) in enumerate(zip(rows,publics,strict=True)):
                path=Path(tmp)/row["case"]
                rec=run(row,public,path,bank,ARMS)
                check=parent[i]["arms"]["reopen_expanded"]
                assert parent[i]["case"]==rec["case"] and rec["charges"]==[check["seed_charge"],*check["charges"]]
                assert rec["base"]==check["decision"] and rec["arms"]["no_review_update"]["decision"]==parent[i]["base"]
                if audit:
                    assert rec==held[i]
                    for arm in ARMS:
                        separate=run(row,public,path/arm,bank,[arm])
                        assert separate["charges"]==rec["charges"] and separate["arms"][arm]==rec["arms"][arm]
                records.append(rec)
    if audit:
        total=sum(len(r["charges"]) for r in records)
        tokens=sum(c["tokens"] for r in records for c in r["charges"])
        save(OUT/"AUDIT.json",dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),each_arm_calls=total,each_arm_tokens=tokens,
            independent_arm_replays=len(rows)*len(ARMS),predictions_sha256=sha(OUT/"PREDICTIONS.json"),protocol_sha256=sha(OUT/"PROTOCOL.json"),
            acceptance={a:dict(Counter(r["arms"][a]["acceptance"] for r in records)) for a in ARMS},physical_new_calls=0,new_cost_cny=0))
    else:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json")})


def score():
    rows=verify()
    au=load(OUT/"AUDIT.json")
    assert au["passed"] and au["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    records=load(OUT/"PREDICTIONS.json")
    for r,old in zip(records,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"]==old["case"]
        r["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    data,_,_,scorer,summary=official.benchmark(OUT,rows,records,(*ARMS,"frozen76"),"strict81","frozen76")
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
        predictions_sha256=au["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase in ("predict","audit"):
        execute(phase=="audit")
    else:
        {"prepare":prepare,"score":score}[phase]()
