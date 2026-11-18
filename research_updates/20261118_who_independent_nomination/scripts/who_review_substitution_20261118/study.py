"""Redirect only an otherwise powerless review slot to independent candidate nomination."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("nomination_source",HERE.parent/"who_independent_nomination_20261118/study.py")
N=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=N
spec.loader.exec_module(N)
B,native,load,save,sha=N.B,N.native,N.load,N.save,N.sha
policy=importlib.import_module(N.rules_pkg.__name__+".review_substitution")
OUT=B.PROJECT/"runs/who_review_substitution184_20261118_01"


def pins():
    paths=[*HERE.glob("*.py"),Path(policy.__file__),B.WORKTREE/"tests/test_review_substitution.py"]
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in paths}


def prepare(out):
    rows=N.verify(N.OUT)
    assert out.is_relative_to(B.PROJECT/"runs") and load(N.OUT/"DONE.json")["audit_sha256"]==sha(N.OUT/"OFFLINE_AUDIT.json")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PUBLIC_COHORT.json",rows)
    p=dict(n=184,code=pins(),nomination_protocol=sha(N.OUT/"PROTOCOL.json"),cohort=sha(out/"PUBLIC_COHORT.json"),
        original_outcome_reference=sha(B.DEFAULT/"PREDICTIONS.json"),arms=list(policy.ARMS),
        design="Use the frozen compact terminal-routed method as parent. Before any new final answers, freeze all184 dispatch boundaries. Healthy early no-candidate/probe exits may use their spare slots. A late facts review is locked if the original source gate has no alternative-direction Reader receipt or records preserved input. On locked paths a parsed original facts verdict cannot authorize a switch. Keep open facts and direct reviews unchanged in the primary policy.",
        nomination="Substitute the archived full numbered text request only when affordable. Require a registered actor+step and original-source evidence. A challenge must agree with the conditional proposer, or a spare early unnumbered witness, or with a positive original Reader action corroborated by the independent rationale.",
        reader_scope="For a third candidate on a late path, rebind the original Reader's observed producer/use quotes to the candidate. Require changed_input with that producer or own_decision with that consumer, a directed source, and the indexed rationale grounded in that same action quote. A rechecked observation is not a new Reader verdict about the new candidate.",
        arms_definition="without_new_candidate restricts admissions to the old pair. without_corroboration allows one source-bound registered independent nomination. early_only and late_only remove the other intervention, executing the genuine parent on unmodified cases. without_guard applies the same independent operator even to open original final reviews. reference executes the native parent on all184.",
        budgets="Same seed plus at most3 post-seed calls and 200000 post-seed token reservation budget. Never dispatch an unaffordable full-trajectory request. Charge a native fallback once. Count actual mixed-format usage per policy and retain all complete invalids. Raw missing seed remains unresolved.",
        metric="Official Who, When and Joint on all184 vs 73/184 parent; report all removals, public48/136 splits, paired changes, unchanged paths, per-arm calls and tokens. All data previously exposed, shared physical responses.",new_calls=0)
    save(out/"PROTOCOL.json",p)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})


def verify(out):
    rows=N.verify(N.OUT)
    p=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"] and p["code"]==pins()
    assert p["nomination_protocol"]==sha(N.OUT/"PROTOCOL.json") and p["original_outcome_reference"]==sha(B.DEFAULT/"PREDICTIONS.json")
    assert p["cohort"]==sha(out/"PUBLIC_COHORT.json") and rows==load(out/"PUBLIC_COHORT.json")
    return rows


class Ready(Exception):
    pass


class Prefix(native.flow.StateFlowCase):
    def ask(self,folder,prompt,payload):
        raw=super().ask(folder,prompt,payload)
        if folder.name=="before":
            self.proposer=raw
        if folder.name=="judge":
            self.reader_packet,self.reader=payload,raw
        return raw

    def review(self,folder,packet,receipt):
        self.parent_packet=packet
        self.verified=receipt
        raise Ready()


def prefix(archive,plain,row,scratch):
    cid=row["case"]
    public,seed,seed_charge=archive.seed(row)
    pre=dict(case=cid,phase=row["phase"],seed_charge=seed_charge,prefix=[],candidate=None,
             boundary="invalid_seed",parent_head=None,affordable=False,request=None,reserve=None)
    if row["invalid_frozen_seed"]:
        return pre,None
    bound,history,packet,cards=native.bootstrap(cid,public,seed)
    gate=B.RecordedGate(archive,cid,True)
    solver=Prefix(gate,bound,history,True)
    try:
        solver.solve(scratch,native.FixedTrial(),packet,cards)
    except Ready:
        receipt=solver.verified
        terminal=B.rule.route_evidence(solver.comparison,receipt,solver.sources,solver.terminal)
        head=B.rule.review_head("terminal_routed",terminal)
        boundary=policy.facts_boundary(head,receipt)
        if boundary in policy.LOCKED:
            for incumbent_state in ("premise_refuted","responsibility_displaced","still_material","unclear"):
                for alternative_state in ("material","not_material","unclear"):
                    raw=dict(incumbent_status=incumbent_state,alternative_status=alternative_state)
                    paths,status=native.flow.decide_facts(raw,solver.comparison,receipt,solver.sources,seed,True)
                    assert not paths and status in ("judger_retained","reader_did_not_support_switch","incumbent_constraint_preserved")
        step=solver.comparison["alternative"]
        pre.update(boundary=boundary,parent_head=head,candidate=dict(agent=cards[step]["recorded_speaker"],step=step))
    except B.InvalidWire:
        pre["boundary"]="completed_invalid"
    else:
        assert solver.status in ("no_candidate","invalid_probe")
        pre["boundary"]="no_candidate"
    pre["prefix"]=gate.charges.copy()
    req=None
    if pre["boundary"]!="completed_invalid":
        req=plain["indexed"].request(row,public)
        pre.update(affordable=N.fits(pre["prefix"],req[1]),request=req[2],reserve=req[1])
    return pre,(public,seed,bound,history,cards,solver,req)


def no_network(stack):
    for key in ("connect","connect_ex"):
        stack.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("No network")))


def make_plans(out):
    rows=verify(out)
    archive=B.Archive()
    plain={"indexed":N.PlainArchive("indexed")}
    (out/"PLANS_STARTED.json").open("x",encoding="utf-8").close()
    plans=[]
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=out) as temp:
        no_network(guard)
        for r in rows:
            pre,_=prefix(archive,plain,r,Path(temp)/r["case"])
            plans.append(pre)
    save(out/"PLANS.json",plans)
    save(out/"PLANS_FROZEN.json",dict(plans=sha(out/"PLANS.json"),protocol=sha(out/"PROTOCOL.json")))
    print(json.dumps(dict(sealed_plans=len(plans),boundaries=dict(Counter(p["boundary"] for p in plans)))))


def reader_witness(solver,history,seed,target,reason):
    if target["step"]==seed["step"] or not hasattr(solver,"reader_packet"):
        return None
    packet=solver.reader_packet
    group,=packet["read_groups"]
    pair=dict(incumbent=seed["step"],alternative=target["step"])
    receipt,status=native.flow.verify_receipt(solver.reader.get(group),pair,packet["common_sources"],packet["read_groups"][group])
    if status!="verified" or not receipt or receipt["direction"]!="alternative" or receipt["relation"] not in ("changed_input","own_decision"):
        return None
    role="producer" if receipt["relation"]=="changed_input" else "consumer"
    quote=receipt[role+"_quote"]
    src=solver.sources[receipt[role]]
    assert src["speaker"]==target["agent"] and src["step"]==target["step"] and quote in src["text"]
    found=N.rules.witness(quote,reason)
    if not found:
        return None
    window_start=history[target["step"]]["content"].find(src["text"])
    assert window_start>=0
    start=window_start+src["text"].index(quote)
    return dict(start=start+found["start"],end=start+found["end"],kind="reader_"+role+"_"+found["kind"])


def nomination(row,pre,ctx,plain,log):
    public,seed,bound,history,cards,solver,request=ctx
    incumbent=N.project(seed)
    target,reason,parsed,charge=plain["indexed"].receive(row,request,cards)
    charges=[*pre["prefix"],charge]
    early=pre["boundary"]=="no_candidate"
    second=plain["original"].request(row,public) if early and target and target!=incumbent else None
    admitted=bool(second and N.fits(charges,second[1]))
    log(dict(case=row["case"],target=target,after_indexed=[c["request"] for c in charges],
             second_request=second[2] if second else None,second_reserve=second[1] if second else None,admitted=admitted))
    other=other_reason=None
    if admitted:
        other,other_reason,_,cost=plain["original"].receive(row,second,cards)
        charges.append(cost)
    corroboration=action=None
    confirm_text=reason
    if target and target!=incumbent:
        event=history[target["step"]]["content"]
        action=N.rules.witness(event,reason)
        if target==pre["candidate"]:
            corroboration="proposal"
            raw=solver.proposer
            if not action:
                confirm_text=raw["hypothesis"]
                action=N.rules.witness(event,confirm_text,raw["search_term"])
        elif target==other:
            corroboration="unnumbered"
            if not action:
                confirm_text=other_reason
                action=N.rules.witness(event,other_reason)
        elif not early:
            rechecked=reader_witness(solver,history,seed,target,reason)
            if rechecked:
                corroboration,action="reader_action",rechecked
    return dict(target=target,parsed=parsed,corroboration=corroboration,witness=action,charges=charges),confirm_text


def run(out,audit=False):
    rows=verify(out)
    seal=load(out/"PLANS_FROZEN.json")
    assert seal["plans"]==sha(out/"PLANS.json") and seal["protocol"]==sha(out/"PROTOCOL.json")
    if audit:
        assert load(out/"PREDICTIONS_FROZEN.json")=={n:sha(out/n) for n in ("PROTOCOL.json","PLANS.json","PREDICTIONS.json")}
        old=load(out/"PREDICTIONS.json")
    else:
        (out/"STARTED.json").open("x",encoding="utf-8").close()
    plans=load(out/"PLANS.json")
    arch=B.Archive()
    plain={view:N.PlainArchive(view) for view in N.SOURCE}
    parent_plans={r["case"]:r["plan"] for r in load(B.DEFAULT/"PLANS.json")}
    parent_results={r["case"]:r for r in load(B.DEFAULT/"PREDICTIONS.json")}
    records=[]
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=out) as temp:
        no_network(guard)
        for ix,(r,planned) in enumerate(zip(rows,plans,strict=True)):
            cid=r["case"]
            path=Path(temp)/cid
            pre,ctx=prefix(arch,plain,r,path/"prefix")
            assert pre==planned
            selected={arm:policy.substitute(arm,pre["boundary"],pre["affordable"]) for arm in policy.ARMS}
            record=dict(case=cid,phase=r["phase"],boundary=pre["boundary"],affordable=pre["affordable"],
                        seed_charge=pre["seed_charge"],proposal=pre["candidate"],selected=selected,nomination=None)
            if ctx:
                public,seed,bound,history,_,_,_=ctx
            else:
                public,seed,_=arch.seed(r)
            source=N.project(seed)
            if any(selected.values()):
                prefile=out/"choices"/cid/"BEFORE_SECOND.json"
                def log(decision):
                    if audit:
                        assert load(prefile)==decision
                    else:
                        save(prefile,decision)
                outcome,explanation=nomination(r,pre,ctx,plain,log)
                record["nomination"]=outcome
                record["second_plan"]=sha(prefile)
            ref=B.solve(arch,path/"parent",r,public,seed,"terminal_routed",parent_plans[cid])
            ref.pop("plan")
            assert ref==parent_results[cid]["arms"]["terminal_routed"]
            assert ref["charges"][:len(pre["prefix"])]==pre["prefix"]
            if pre["boundary"] in policy.LOCKED:
                assert ref["decision"]==source
            record["parent"]=ref
            record["arms"]={}
            for arm,used in selected.items():
                decision=ref["decision"]
                status=ref["status"]
                citation=None
                if used:
                    decision,status=source,"nomination_retained"
                    if policy.choose(arm,outcome["target"],source,pre["candidate"],outcome["corroboration"],outcome["witness"]):
                        confirmed,status,citation=N.commit(bound,history,outcome["target"],outcome["witness"],explanation)
                        decision=confirmed or source
                record["arms"][arm]=dict(decision=decision,status=status,citation=citation)
            for charges in [ref["charges"]]+([outcome["charges"]] if any(selected.values()) else []):
                assert all(N.fits(charges[:i],c["reserve"]) and c["tokens"]<=c["reserve"] for i,c in enumerate(charges))
            if audit:
                assert record==old[ix],cid
            records.append(record)
    if not audit:
        save(out/"PREDICTIONS.json",records)
        save(out/"PREDICTIONS_FROZEN.json",{n:sha(out/n) for n in ("PROTOCOL.json","PLANS.json","PREDICTIONS.json")})
        print(json.dumps(dict(sealed=True,n=len(records),new_calls=0)))
    else:
        stats=dict(passed=True,n=184,native_reference_paths_reproduced=184,case_arm_decisions=184*len(policy.ARMS),
            original_seed_retained_on_every_locked_reference=True,
            primary_substitutions=sum(r["selected"]["full"] for r in records),
            prefix_and_admission_plans_verified=True,physical_new_calls=0,unknown=0,
            protocol_sha256=sha(out/"PROTOCOL.json"),plans_sha256=sha(out/"PLANS.json"),predictions_sha256=sha(out/"PREDICTIONS.json"))
        save(out/"OFFLINE_AUDIT.json",stats)
        print(json.dumps(stats))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","plan","run","audit"))
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    if args.phase=="prepare":
        prepare(args.out.resolve())
    elif args.phase=="plan":
        make_plans(args.out.resolve())
    else:
        run(args.out.resolve(),args.phase=="audit")
