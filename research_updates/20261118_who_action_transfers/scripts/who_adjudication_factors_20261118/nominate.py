"""Try fresh source-registered nominations from narrative and reading coordinates at zero additional model calls."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing, nullcontext
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import tempfile

import attrition
import cohort
import contracts as rules
import fixed
from selective_worktree_rules import who_proposal_roles as policy

a,s,ids=cohort.a,cohort.s,cohort.ids
load,save,sha=cohort.load,cohort.save,cohort.sha
OUT=s.ROOT/"runs/who_third_coordinate184_20261118_01"


def code():
    return {p.resolve().relative_to(s.ROOT).as_posix():sha(p) for p in (Path(__file__),Path(policy.__file__),
            rules.HERE/"test_roles.py",Path(ids.family.runner.deploy.__file__),Path(policy.text.__file__))}


def prepare():
    rows,caps=cohort.verify()
    assert len(rows)==184
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=184,caps=caps,arms=list(policy.MODES),code=code(),reference=sha(cohort.REF/"PREDICTIONS.json"),
        motivation=sha(attrition.OUT/"FAILURES.json"),
        design="Run the published 83 workflow in chronological order on all 184 cases. Reuse only its actually billed initial diagnosis and proposal, including its reading pivot, consumer coordinate and explicit coordinate mentions in its hypothesis or the seed reason. Exclude seed, originally proposed alternative and final incumbent. A new action can affect the final verdict only if its quote is bound at the new step through the native registrar. Record all legal extra coordinates even when unauthored or ambiguous, and separately count those with an authored source.",
        interventions="The primary requires two explicit, affirmative responsibility claims at the same individual third step, one in each admitted model response, plus distinctive action overlap with the original trace. Tests include one claim with a reading role or seed mention, removal of the action overlap, simply trusting a role or a textual reference, and substituting a nearest other authored step of the same actor. The two replies are correlated views from the same model. Neither a reading location nor a quoted step reference is itself evidence of blame.",
        exposure="Designed after observing that 85 of the 101 deployed misses had neither a correct seed nor a correct nominated alternative. A label-free preflight examined metadata and five proposals' textual format. Those case identities and all attribution labels are excluded from the policy. First seal all predictions and ledger paths, then use official parser to quantify additional candidate coverage and true/false switches."))
    save(OUT/"PROTOCOL_FROZEN.json",{"sha256":sha(OUT/"PROTOCOL.json")})


def verify():
    rows,caps=cohort.verify()
    p=load(OUT/"PROTOCOL.json")
    assert p["code"]==code() and p["reference"]==sha(cohort.REF/"PREDICTIONS.json") and p["caps"]==caps
    assert p["motivation"]==sha(attrition.OUT/"FAILURES.json") and sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return rows,caps


def execute(audit):
    rows,caps=verify()
    pubs={r["case"]:s.public_case(r) for r in rows}
    ref={r["case"]:r for r in load(cohort.REF/"PREDICTIONS.json")}
    binding=sha(OUT/"PROTOCOL.json")
    if audit:
        assert all(sha(OUT/k)==h for k,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
    records=[]
    with s.offline(),tempfile.TemporaryDirectory(dir=rules.HERE) as tmp:
        folder=Path(tmp)
        archive=a.parent.parent.ProposalSources()
        bank=fixed.wire.PhysicalBytes(archive) if audit else archive
        frames={}
        @lru_cache(maxsize=None)
        def exchange(case):
            def get(n,req):
                raw=bank(n,req)
                target=frames.setdefault(case,{})
                assert req.stage not in target
                detail=None
                if req.stage=="before":
                    try:
                        detail=json.loads(json.loads(raw)["choices"][0]["message"]["content"])
                    except ValueError:
                        pass
                target[req.stage]=(req.key,detail if isinstance(detail,dict) else None)
                return raw
            return get
        with (fixed.wire.file_boundary() if audit else nullcontext()),ExitStack() as stack:
            deployed,schedule=ids.family.runner.deploy.execute(rows,pubs,exchange,folder,caps,binding)
            books={phase:stack.enter_context(closing(sqlite3.connect((folder/(phase+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True))) for phase in schedule}
            for row in rows:
                c=row["case"];public=pubs[c];base=deployed[c]["decision"];fees=deployed[c]["charges"]
                assert base==ref[c]["arms"]["reference83"]["decision"] and fees==ref[c]["charges"]
                assert [v[0] for v in frames[c].values()]==[f["request"] for f in fees]
                seed=ids.family.old.entry.admitted_seed(books[row["phase"]],row,public,fees[0])
                proposal=frames[c].get("before",(None,None))[1]
                trace=policy.text.Trace(public,a.b.registry(public))
                fresh=policy.build(trace,seed,proposal,base)
                arms={}
                state=None
                for mode in policy.MODES:
                    pick=policy.choose(mode,fresh,trace,base,seed)
                    decision=base;status="retained"
                    if pick:
                        target=pick["decision"];citation=pick["cite"]
                        if state is None:
                            bound,history,_,_=a.e.native.bootstrap(c,public,seed)
                            state=(bound,history)
                        assert citation==policy.text.source.locator(public["history"],target["step"],citation["start"],citation["end"])
                        registered,status,proof=a.b.nom.commit(*state,target,
                            dict(start=citation["start"],end=citation["end"],kind="explicit_third_step"),
                            "The step mentioned in the existing diagnosis is anchored to this authored action in the trace.")
                        if status=="committed":
                            assert registered==target and proof["sha256"]==citation["sha256"]
                            decision=registered
                    arms[mode]=dict(decision=decision,status=status,proposed=pick["decision"] if pick else None)
                records.append(dict(case=c,group=row["group"],phase=row["phase"],base=base,arms=arms,
                                    additional=fresh,charges=fees))
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json")})
    else:
        assert records==load(OUT/"PREDICTIONS.json")
        save(OUT/"AUDIT.json",dict(passed=True,exact_parent_ledgers=184,calls=sum(len(r["charges"]) for r in records),
            tokens=sum(f["tokens"] for r in records for f in r["charges"]),new_remote_calls=0,new_cost_cny=0,
            protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))


def grade():
    rows,_=verify()
    rec=load(OUT/"PREDICTIONS.json");audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    prior={r["case"]:r for r in load(attrition.OUT/"FAILURES.json")["per_case"]}
    for r,old in zip(rec,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"]==old["case"]
        r["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    official=fixed.official_parser()
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,rec,(*policy.MODES,"frozen76"),"reference83","frozen76")
    hits={r["case"]:[] for r in rec}
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for i in range(max(len(r["additional"]) for r in rec)):
            choices={r["case"]:r["additional"][i]["decision"] if i<len(r["additional"]) else None for r in rec}
            decoded=official.exported(scorer,Path(scratch),str(i),rows,choices)
            for case,row in decoded.items():
                if (row.get("predicted_agent"),row.get("predicted_step"))==tuple(gold[case]):
                    hits[case].append(i)
    pools={}
    for label,filt in (("all",lambda r:True),("authored",lambda r:bool(r["cite"])),("role",lambda r:bool(r["roles"])),
                       ("probe_text",lambda r:r["in_probe"]),("seed_text",lambda r:r["in_seed"]),
                       ("positive_source",lambda r:r["grounded"] and r["probe_positive"])):
        offered=covered=candidates=0;unavailable=[];wrong=[]
        for r in rec:
            case=r["case"]
            ids=[i for i,item in enumerate(r["additional"]) if filt(item)]
            offered+=bool(ids);candidates+=len(ids)
            if set(ids)&set(hits[case]):
                covered+=1
                if not prior[case]["correct"]["final"]:
                    wrong.append(case)
                if prior[case]["category"]=="neither_seed_nor_proposal_correct":
                    unavailable.append(case)
        pools[label]=dict(offered=offered,candidates=candidates,covered=covered,previous_failures=wrong,
                          previously_without_correct_coordinate=unavailable)
    activity={mode:dict(proposed=sum(bool(r["arms"][mode]["proposed"]) for r in rec),
                        changed=sum(r["arms"][mode]["decision"]!=r["base"] for r in rec),
                        paired=official.pairs(list(data.values()),mode,"reference83")) for mode in policy.MODES}
    save(OUT/"COVERAGE.json",dict(pools=pools,activity=activity,predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=pin,
         coverage_sha256=sha(OUT/"COVERAGE.json"),audit_sha256=sha(OUT/"AUDIT.json"),predictions_sha256=audit["predictions_sha256"]))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()},pools["all"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=cli.parse_args().stage
    if stage in ("predict","audit"):
        execute(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
