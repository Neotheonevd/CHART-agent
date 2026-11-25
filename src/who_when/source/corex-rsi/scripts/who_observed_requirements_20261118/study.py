"""Freeze, execute and independently audit the public cohort with exactly the parent's provider usage."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import tempfile
from unittest.mock import patch

import observed_case as entry
import controlled

B,p,native=entry.B,entry.p,entry.native
sha,load,save=B.sha,B.load,B.save
OUT=B.PROJECT/"runs/who_observed_requirements184_20261118_01"
PARENT=B.PROJECT/"runs/who_owned_transfer184_20261118_01"


def pins():
    files=[*entry.HERE.glob("*.py"),entry.prior_file,Path(entry.nav.__file__),Path(entry.material.__file__),
           B.WORKTREE/"tests/test_observed_requirements.py",B.WORKTREE/"draft_rsi/transfer_retrieval.py",
           B.WORKTREE/"draft_rsi/distinguishing_actions.py",B.WORKTREE/"draft_rsi/action_transfers.py"]
    return {f.relative_to(B.PROJECT).as_posix():sha(f) for f in sorted(files)}


def prepare():
    control=load(PARENT/"AUDIT.json")
    assert control["passed"] and control["counts"]["joint"]==76 and control["decisions_sha256"]==sha(PARENT/"DECISIONS.json")
    rows=entry.x.cohort()
    assert len(rows)==184 and len({r["case"] for r in rows})==184
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(code=pins(),arms=list(entry.ARMS),settings=entry.CONFIG,cohort=sha(p.COHORT),
         n=184,prior=control["decisions_sha256"],prior_audit=sha(PARENT/"AUDIT.json"),
         primary="Full vs frozen 76/184 parent for official joint, with paired outcomes, actor and step. Full public cohort. "
                 "The cohort has been inspected in prior development, never use failure annotations to select inference cases.",
         browser="Reconstruct dispatch + browser report + prospective planner ledger. Compare task, directive, actual "
                 "operation and reported landing on the same source-bound year, domain, temporal scope, extreme, order or season. "
                 "Only a positive competing value produces a deviation. A change after a correct click does not blame that worker. "
                 "Suppress a trace-level attribution when a later same-topic action satisfies the requested scope and the planner "
                 "observes progress. Also test repeated blocked actions and rank actual arguments against separate planner reactions.",
         program="Passively inspect one Python code fence with a successful recorded terminal exit. A printed expression must "
                 "depend on a constructed literal collection through supported assignments and transformations. Drop unresolved "
                 "or external dependencies. Require a seed diagnosis of substitution, explicit source admission or prior failed "
                 "attempt, and reuse of the output in the final substantive utterance. Actor changes require the incumbent to "
                 "have consumed the result and the source to acknowledge substitution. The path is static evidence, not a re-execution.",
         controls="Drop one source mechanism or requirement at a time using the preregistered settings. Retain original on ties. "
                  "The parent is regenerated from the original frozen seed and native provider receipts on every case.",
         controlled="For every registered browser search whose physical URL echoes the query and which shares a single year or "
                    "domain with its directive, alter the location of the changed value in a local constructed trajectory. Swap "
                    "the two values and score local owner and unresolved action after an optional corrective attempt. Structure "
                    "and spelling come from real templates; the controlled outcomes are constructed and are not attribution scores.",
         resource="Same per-case seed and every post-seed model request/response/token across all arms. The additions are local "
                  "parsing and source registration. No new network or provider call. Grade only after all predictions are sealed."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    q=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and q["code"]==pins()
    assert q["cohort"]==sha(p.COHORT) and q["prior"]==sha(PARENT/"DECISIONS.json") and q["prior_audit"]==sha(PARENT/"AUDIT.json")
    return entry.x.cohort()


def audit_source(public,proof):
    h=public["history"]
    checked=Counter()
    web=proof["browser"]
    for c in [*web["direct"],*web["repeated"],*([web["ranked"]] if web["ranked"] else [])]:
        l,r=c["evidence_span"]
        assert entry.nav.tr.digest(h[c["step"]]["content"][l:r])==c["evidence_sha256"]
        checked["browser_evidence_spans"]+=1
    for c in proof["material"]["candidates"]:
        l,r=c["root_span"]
        assert entry.nav.tr.digest(h[c["step"]]["content"][l:r])==c["root_sha256"]
        pl,pr=c["print_span"]
        assert 0<=pl<pr<=len(h[c["step"]]["content"]) and h[c["step"]]["content"][pl:pr].startswith(("print(","display(","print (","display ("))
        checked["constructed_roots"]+=1
        for step,windows in [(c["terminal_output"],c["observed_value_spans"]),(c["terminal_step"],c["terminal_value_spans"])]:
            for v in windows:
                left,right=v["span"]
                assert entry.nav.tr.digest(h[step]["content"][left:right])==v["sha256"]
                checked["program_value_spans"]+=1
    return checked


def run(audit):
    rows=verify()
    parent=load(PARENT/"DECISIONS.json")
    if audit:
        assert all(sha(OUT/n)==s for n,s in load(OUT/"PREDICTIONS_FROZEN.json").items())
        earlier=load(OUT/"PREDICTIONS.json")
        earlier_cf=load(OUT/"CONTROLLED.json")
    else:
        (OUT/"STARTED").open("x").close()
    records,cfs=[],[]
    counts=Counter()
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for key in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline assurance")))
        archive=B.Archive()
        for i,(r,old) in enumerate(zip(rows,parent,strict=True)):
            cid=r["case"]
            assert cid==old["case"]
            public,seed,fee=archive.seed(r)
            p.shown_to_seed(r,public,archive.seeds[cid])
            gate=p.Gate(archive,cid,False)
            base=entry.parent.run_case(cid,public,seed,Path(scratch)/cid,gate)
            assert base=={key:old[key] for key in ("decision","status","certificate","citation")}
            assert old["charges"]==gate.charges and fee==old["seed_charge"]
            proof=entry.evidence(public,seed)
            arms=entry.decide(cid,public,seed,base,proof,entry.ARMS)
            assert arms["control"]["decision"]==old["decision"]
            record=dict(case=cid,phase=r["phase"],group=r["group"],base=base["decision"],
                seed_charge=fee,charges=gate.charges,proof=proof,arms=arms)
            if audit:
                verify_gate=p.Gate(archive,cid,False)
                assert entry.run_case(cid,public,seed,Path(scratch)/(cid+"-single"),verify_gate)==arms["full"]
                assert verify_gate.charges==gate.charges and record==earlier[i],cid
                counts.update(audit_source(public,proof))
            records.append(record)
            cfs.extend(controlled.cases(entry.nav.attempts(public["history"]),cid,r["phase"]))
    summary=controlled.summarize(cfs)
    live=dict(cases=len(records),changes={a:sum(r["arms"][a]["status"]=="committed" for r in records) for a in entry.ARMS},
              browser_attempts=sum(r["proof"]["browser"]["episodes"] for r in records),
              browser_assessments=sum(r["proof"]["browser"]["assessments"] for r in records),
              browser_confirmed_queries=sum(r["proof"]["browser"]["confirmed_searches"] for r in records),
              boundary_types=dict(Counter(t["side"] for r in records for t in r["proof"]["browser"]["boundaries"])),
              repeated_candidates=sum(len(r["proof"]["browser"]["repeated"]) for r in records),
              sliced_programs=sum(r["proof"]["material"]["programs_with_traced_output"] for r in records),
              material_candidates=sum(len(r["proof"]["material"]["candidates"]) for r in records))
    if audit:
        assert cfs==earlier_cf["per_intervention"] and summary==earlier_cf["summary"]
        save(OUT/"AUDIT.json",dict(passed=True,**live,controlled=summary,checked_source_records=dict(counts),
             exact_parent_ledgers=184,independent_single_arm_entries=184,logical_calls=sum(1+len(r["charges"]) for r in records),
             logical_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in records),
             physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None,cohort=sha(p.COHORT),
             predictions_sha256=sha(OUT/"PREDICTIONS.json"),controlled_sha256=sha(OUT/"CONTROLLED.json"),protocol_sha256=sha(OUT/"PROTOCOL.json")))
    else:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"CONTROLLED.json",dict(summary=summary,per_intervention=cfs))
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","CONTROLLED.json","PREDICTIONS.json")})
    print(json.dumps(dict(real=live,constructed=summary["all"],verified_source_counts=counts)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit"))
    phase=cli.parse_args().phase
    if phase=="prepare":
        prepare()
    else:
        run(phase=="audit")
