"""Freeze the cohort allocator, score all cases after prediction, and verify every admitted receipt."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile

import allocate as a

s,e,io=a.s,a.e,a.io
sha,load,save=s.sha,s.load,s.save
OUT=s.ROOT/"runs/who_cohort_allocation184_20261118_01"
PHASES=("calibration","evaluation")


def pins():
    files=[*a.HERE.glob("*.py"),Path(a.budget.__file__),Path(a.policy.__file__)]
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in files}


def base_caps():
    rec=s.frozen()
    caps={}
    for phase in PHASES:
        cells=[r["arms"]["retained80"] for r in rec if r["phase"]==phase]
        fees=[c for v in cells for c in [v["seed_charge"],*v["charges"]]]
        caps[phase]=dict(calls=len(fees),tokens=sum(c["tokens"] for c in fees))
    assert sum(c["calls"] for c in caps.values())==515 and sum(c["tokens"] for c in caps.values())==2725222
    return caps


def prepare():
    rows=a.parent.verify()
    aud=load(a.parent.OUT/"AUDIT.json")
    assert aud["passed"] and aud["predictions_sha256"]==sha(a.parent.OUT/"PREDICTIONS.json") and len(rows)==184
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=184,arms=list(a.ARMS),code=pins(),caps=base_caps(),cohort=sha(a.b.entry.p.COHORT),
        previous=aud["predictions_sha256"],previous_audit=sha(a.parent.OUT/"AUDIT.json"),
        primary="online versus the frozen retained80 and unconstrained original81 on the identical 184 cases. "
                "All initial queries in each phase are completed before reviews. Preserve the original active review path, eliminate "
                "unreachable switches and reinvest only its measured slack in previously closed cases. Both calls and tokens have hard caps.",
        schedule="Use the 48/136 split with its original realized budgets, independently for every arm. Check real wire reservations "
                 "before every dispatch. All 184 remain in the denominator, including a case unable to obtain additional calls. "
                 "No new opening with fewer than three remaining call positions. Rank by smoothed source-supported alternative probability "
                 "over estimated token cost, retaining original cohort order for exact ties. Never read future wire usage or correctness.",
        pruning="A Reader can be elided only if there is no structurally possible alternative-supporting ordered/source-bound receipt "
                "and a source-bound final comparison in any displayed group. A facts review is elided when its verified direction cannot "
                "authorize a switch or the documented handoff was preserved. The direct reviewer can accept an alternative despite a "
                "preserved handoff. No synthetic result is inserted. Re-run the remaining registration from the actually admitted prefix.",
        feedback="Start with only role/step consistency and a verbatim task-independent object passed to a later different actor. "
                 "Update from actually budgeted source-validated edges and returned token usage. Partial budget-denied paths do not teach "
                 "the updater. Online arms may read earlier deployed receipts in the same phase. frozen48 stops updating after calibration. "
                 "No separate calibration requests and no attribution labels.",
        alternatives="Remove value learning, token learning or both; process original order; spend without pruning; or pool all valid "
                     "seed-only cases so compact and expanded reviews compete. efficient80 never reopens. pruned_all tests the complete "
                     "pruned reopened policy outside the old cohort cap. original80 and original81 verify the physical reference ledgers.",
        exposure="Prior 80/184 and 81/184 and their known discordances have been studied on this development corpus. No case IDs enter "
                 "the allocator. Mandatory query budget is handled first; a missing archive body is an error, not an outcome. Freeze every "
                 "arm and its chronological budget/learning trace before applying the official scorer.",
        accounting="Logical usage by physically recorded deepseek-flash return; cohort calls plus input/output tokens. Training costs included. "
                   "Offline sockets disabled. Unknown/unverified transactions retain reservations. Do not infer a CNY invoice."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    protocol=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and protocol["code"]==pins()
    assert protocol["caps"]==base_caps() and protocol["cohort"]==sha(a.b.entry.p.COHORT)
    assert protocol["previous"]==sha(a.parent.OUT/"PREDICTIONS.json") and protocol["previous_audit"]==sha(a.parent.OUT/"AUDIT.json")
    return a.parent.verify()


def capture(r,registry):
    seq=[]
    for fee in r["charges"]:
        k=fee["request"]
        assert registry.setdefault(k,fee)==fee
        seq.append(k)
    return {**{k:v for k,v in r.items() if k!="charges"},"requests":seq}


def resources(records,schedule):
    resources={}
    for arm in a.ARMS:
        rules=Counter()
        for r in records:
            obs=r["arms"][arm]["observed"]
            if obs and obs["pruned"]:
                rules[obs["pruned"]]+=1
        parts=schedule[arm]
        resources[arm]=dict(calls=sum(v["final"]["calls"] for v in parts.values()),
            tokens=sum(v["final"]["tokens"] for v in parts.values()),pruned=dict(rules),
            scheduled=sum(len(v["opening_order"]) for v in parts.values()),
            denied_cases=sum(bool(r["arms"][arm]["denied"]) for r in records),
            new_calibration_calls=0)
    return resources


def execute(audit):
    rows=verify()
    binding=sha(OUT/"PROTOCOL.json")
    caps=base_caps()
    publics={r["case"]:s.public_case(r) for r in rows}
    if audit:
        assert all(sha(OUT/n)==v for n,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        original=load(a.parent.OUT/"PREDICTIONS.json")
        old_schedule=load(OUT/"ALLOCATION.json")
        held=load(OUT/"PREDICTIONS.json")
    records=[dict(case=r["case"],group=r["group"],phase=r["phase"],base=None,receipts={},arms={}) for r in rows]
    schedule={}
    a.cached_plan.cache_clear()
    a.cached_features.cache_clear()
    with s.offline():
        provider=a.parent.parent.ProposalSources()
        backend=a.parent.parent.wire_audit.PhysicalBytes(provider) if audit else provider
        for arm in a.ARMS:
            with tempfile.TemporaryDirectory(dir=a.HERE) as temp:
                with (a.parent.parent.wire_audit.file_boundary() if audit else nullcontext()):
                    results,history=a.execute(arm,rows,publics,lambda _:backend,Path(temp),caps,work_identity=binding)
                schedule[arm]=history
                if audit:
                    assert history==old_schedule[arm]
                    for group in PHASES:
                        v=history[group]
                        assert (v["final"]["calls"]<=caps[group]["calls"] and v["final"]["tokens"]<=caps[group]["tokens"]) or arm not in a.LIMITED
                        for case,desc in v["source_features"].items():
                            edge=desc["transfer"]
                            if edge:
                                events=publics[case]["history"]
                                assert edge["other"]>edge["step"]
                                for step,l,z,k in (("step","start","end","source_sha256"),("other","other_start","other_end","other_sha256")):
                                    val=events[edge[step]]["content"][edge[l]:edge[z]]
                                    assert a.policy.hashlib.sha256(val.encode()).hexdigest()==edge[k]
            for index,rec in enumerate(records):
                case=rec["case"]
                v=results[case]
                rec["arms"][arm]=capture(v,rec["receipts"])
                if arm=="original80":
                    rec["base"]=v["decision"]
                if audit:
                    assert rec["arms"][arm]==held[index]["arms"][arm]
                    if arm in ("original80","original81"):
                        ref=original[index]["arms"]["retained80" if arm=="original80" else "reopen_expanded"]
                        assert original[index]["case"]==case and all(v[k]==ref[k] for k in ("decision","status","citation"))
                        assert all(v["charges"][0][k]==v0 for k,v0 in ref["seed_charge"].items()) and v["charges"][1:]==ref["charges"]
            print(("Audited" if audit else "Ran"),arm,flush=True)
    if audit:
        assert held==records and schedule==old_schedule
        cost=resources(records,schedule)
        save(OUT/"AUDIT.json",dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),exact_81_ledgers=len(rows),
            separately_reconstructed_arm_cases=len(rows)*len(a.ARMS),resources=cost,protocol_sha256=binding,
            predictions_sha256=sha(OUT/"PREDICTIONS.json"),schedule_sha256=sha(OUT/"ALLOCATION.json"),
            new_remote_calls=0,physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None))
    else:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"ALLOCATION.json",schedule)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PREDICTIONS.json","ALLOCATION.json","PROTOCOL.json")})


def grade():
    rows=verify()
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    records=load(OUT/"PREDICTIONS.json")
    for r,old in zip(records,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"]==old["case"]
        r["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    data,_,_,scorer,summary=official.benchmark(OUT,rows,records,(*a.ARMS,"frozen76"),"online","frozen76")
    for phase,v in summary.items():
        sel=[r for r in data.values() if phase in ("all",r["phase"],r["group"])]
        v["vs80"]={arm:official.pairs(sel,arm,"original80") for arm in a.ARMS}
        v["vs81"]={arm:official.pairs(sel,arm,"original81") for arm in a.ARMS}
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase in ("predict","audit"):
        execute(phase=="audit")
    else:
        {"prepare":prepare,"score":grade}[phase]()
