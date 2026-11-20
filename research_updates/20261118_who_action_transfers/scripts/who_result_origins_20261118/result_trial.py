"""Freeze, run and score observed result provenance against the 78-case public development reference."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_decision_delivery_20261118"))
import trial as parent
from selective_worktree_rules import result_origins as policy
import interventions

B,entry,sha,load,save=parent.B,parent.entry,parent.sha,parent.load,parent.save
OUT=B.PROJECT/"runs/who_result_origins184_20261118_01"


def pins():
    files=[Path(v.__file__).resolve() for v in (parent,policy,policy.arithmetic,policy.artifact,policy.material,interventions)]
    files.extend([Path(__file__),B.WORKTREE/"tests/test_result_origins.py"])
    return {f.relative_to(B.PROJECT).as_posix():sha(f) for f in files}


def dependencies():
    return {n:sha(parent.OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json","AUDIT.json","DONE.json")}


def prepare():
    rows=parent.verify()
    assert len(rows)==184 and len({r["case"] for r in rows})==184
    assert load(parent.OUT/"DONE.json")["audit_sha256"]==sha(parent.OUT/"AUDIT.json")
    assert load(parent.OUT/"AUDIT.json")["predictions_sha256"]==sha(parent.OUT/"PREDICTIONS.json")
    OUT.mkdir(parents=True,exist_ok=False)
    doc=dict(code=pins(),inputs=dependencies(),cohort=sha(entry.p.COHORT),arms=list(policy.ARMS),n=len(rows),
        primary="All 184 public trajectories. Compare full to the registered decision-and-dispatch 78/184 parent, "
                "plus paired conditions that individually remove a source family or alter the assignment of responsibility. "
                "Keep the 76/184 reference for the shared official scoring checks.",
        numeric="Parse a bounded set of arithmetic, numeric-vector and statistics AST nodes without executing trace code. "
                "Match the entire original output line sequence, perturb a literal vector coordinate, require the displayed "
                "numeric value to change, compare earlier suppliers, final consumption, synthetic source admission and diagnosis.",
        artifact="Follow trace-local literal CSV or table columns, an explicit successful top-level write and a later read "
                 "of the same path, column selection, predicates and the terminal's observed scalar output. Overwrites "
                 "invalidate prior contents. A generated random column is a structural dependence; its draws are not replayed. "
                 "Compare the actual materializer, a preceding failed attempt, and the downstream reader/calculator.",
        controlled="On every eligible successful real program with an admitted material origin and downstream result, "
                   "counterfactually vary inputs, original supplying actor, task-provided values, intervening overwrite, "
                   "read path, consistent rename or retraction of the final result, as applicable. Separately measure "
                   "ownership or abstention. Raw execution of trajectory programs is never part of this experiment.",
        resource="Replay precisely the same archived physical requests/responses and token counts for every case. "
                 "Disable network. Freeze all conditions before grading and audit the production entry independently.",
        exposure="This is the previously reused public development set. The original program structures and previous "
                 "78/184 score were examined. The official attribution labels, correctness flags, case IDs and score "
                 "comparisons are excluded from nomination. No fresh provider inference took place.")
    save(OUT/"PROTOCOL.json",doc)
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    doc=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert doc["code"]==pins() and doc["inputs"]==dependencies() and doc["cohort"]==sha(entry.p.COHORT)
    return parent.verify()


def decide(case,public,proof,base,seed,arms):
    registered={}
    answers={}
    for arm in arms:
        offer=policy.choose(proof,public["history"],base,arm)
        decision,status,citation=base,"parent",None
        proposed={k:offer[k] for k in ("agent","step")} if offer else None
        if proposed and proposed!=base:
            key=entry.native.digest(offer)
            if key not in registered:
                registered[key]=entry.register(case,public,seed,offer)
            value,status,citation=registered[key]
            decision=value or base
        answers[arm]=dict(decision=decision,nomination=proposed,status=status,citation=citation)
    return answers


def run_case(case,public,seed,folder,transport,arm="full"):
    entry.native.reject_gold(public)
    entry.native.reject_gold(seed)
    if arm=="frozen76":
        return dict(decision=entry.parent.run_case(case,public,seed,folder,transport)["decision"],
                    nomination=None,status="parent",citation=None)
    base=parent.run_case(case,public,seed,folder,transport)["decision"]
    return decide(case,public,policy.trace(public,seed),base,seed,(arm,))[arm]


def check_windows(public,obj):
    if isinstance(obj,list):
        return sum(check_windows(public,v) for v in obj)
    if not isinstance(obj,dict):
        return 0
    if {"step","span","sha256"}<=obj.keys():
        l,r=obj["span"]
        assert policy.window(public["history"],obj["step"],(l,r))=={k:obj[k] for k in ("step","span","sha256")}
        return 1
    return sum(check_windows(public,v) for v in obj.values())


def run(audit):
    rows=verify()
    earlier=load(parent.OUT/"PREDICTIONS.json")
    if audit:
        assert all(sha(OUT/n)==s for n,s in load(OUT/"PREDICTIONS_FROZEN.json").items())
        frozen=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    records,controls=[],[]
    checked=0
    with ExitStack() as guards,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for key in ("connect","connect_ex"):
            guards.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline assurance")))
        archive=B.Archive()
        for i,(row,ref) in enumerate(zip(rows,earlier,strict=True)):
            case=row["case"]
            assert case==ref["case"]
            public,seed,cost=archive.seed(row)
            entry.p.shown_to_seed(row,public,archive.seeds[case])
            gate=entry.p.Gate(archive,case,False)
            v76=entry.parent.run_case(case,public,seed,Path(scratch)/case,gate)["decision"]
            original=parent.decide(case,public,seed,v76,["phase_aware"])["phase_aware"]
            assert original==ref["arms"]["phase_aware"] and v76==ref["base"]
            assert (gate.charges,cost)==(ref["charges"],ref["seed_charge"])
            base=original["decision"]
            proof=policy.trace(public,seed)
            answers=decide(case,public,proof,base,seed,policy.ARMS)
            answers["frozen76"]["decision"]=v76
            record=dict(case=case,phase=row["phase"],group=row["group"],base=base,proof=proof,arms=answers,
                        seed_charge=cost,charges=gate.charges)
            if audit:
                independent=entry.p.Gate(archive,case,False)
                assert run_case(case,public,seed,Path(scratch)/(case+"-entry"),independent)==answers["full"]
                assert independent.charges==gate.charges and record==frozen[i],case
                checked+=check_windows(public,proof)
                for a in answers.values():
                    w=a["citation"]
                    if w:
                        assert w["sha256"]==policy.tr.digest(public["history"][w["step"]]["content"][w["start"]:w["end"]])
            records.append(record)
            controls.extend(interventions.controls(public,seed,proof,case,row["phase"]))
    validation=dict(summary=interventions.summarize(controls),cases=controls)
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"INTERVENTIONS.json",validation)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PREDICTIONS.json","PROTOCOL.json","INTERVENTIONS.json")})
        print("Sealed all 184 trajectories and all policy arms.")
        return
    assert load(OUT/"INTERVENTIONS.json")==validation
    counts=Counter()
    for r in records:
        counts.update(r["proof"]["counts"])
    summary=dict(passed=True,n=len(records),exact_parent_ledgers=184,independent_entries=184,
         source_spans_checked=checked,coverage_counts=dict(counts),
         cases_with_paths=sum(bool(r["proof"]["paths"]) for r in records),
         nominations={a:sum(r["arms"][a]["nomination"] is not None for r in records) for a in policy.ARMS},
         interventions=validation["summary"],logical_calls=sum(1+len(r["charges"]) for r in records),
         logical_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in records),
         physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None,
         predictions_sha256=sha(OUT/"PREDICTIONS.json"),protocol_sha256=sha(OUT/"PROTOCOL.json"),
         interventions_sha256=sha(OUT/"INTERVENTIONS.json"))
    save(OUT/"AUDIT.json",summary)
    print(json.dumps({k:summary[k] for k in ("n","cases_with_paths","source_spans_checked","coverage_counts")}))


def grade():
    rows=verify()
    assert all(sha(OUT/n)==s for n,s in load(OUT/"PREDICTIONS_FROZEN.json").items())
    aud=load(OUT/"AUDIT.json")
    assert aud["passed"] and aud["predictions_sha256"]==sha(OUT/"PREDICTIONS.json") and aud["independent_entries"]==len(rows)
    sys.path.insert(0,str(HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    records=load(OUT/"PREDICTIONS.json")
    data,_,_,scorer,summary=official.benchmark(OUT,rows,records,policy.ARMS,"full","frozen76")
    prior=load(parent.OUT/"SCORES.json")["per_case"]
    for ref in prior:
        assert all(data[ref["case"]]["arms"]["parent"][k]==ref["arms"]["phase_aware"][k] for k in ("actor","step","joint"))
    for name,group in summary.items():
        items=[item for item in data.values() if name in ("all",item["phase"],item["group"])]
        group["vs_frozen76"]=group.pop("vs_parent")
        group["vs_parent"]={a:official.pairs(items,a,"parent") for a in policy.ARMS if a!="parent"}
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),
         official_scorer_sha256=scorer,predictions_sha256=aud["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print(json.dumps(dict(arms=summary["all"]["arms"],paired=summary["all"]["primary_vs"]["parent"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase=="prepare":
        prepare()
    elif phase=="score":
        grade()
    else:
        run(phase=="audit")
