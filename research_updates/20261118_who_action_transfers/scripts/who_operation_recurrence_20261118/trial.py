"""Compare operation origin and informed retry on the frozen 184 trajectories."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

import recurrence_entry as rt
import intervene

b, policy = rt.b, rt.policy
project = b.B.PROJECT
out = project/"runs/who_operation_recurrence184_20261118_01"
spec = importlib.util.spec_from_file_location("recurrence_cross_source",rt.HERE.parent/"who_cross_format_20261118/experiment.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
load, save, sha = b.load, b.save, b.sha
arms = (*policy.ARMS,"cross_then_full","cross79","retained80","frozen76")
test_file = b.B.WORKTREE/"tests/test_operation_competition.py"


def pins():
    files = (Path(__file__),Path(rt.__file__),Path(intervene.__file__),Path(policy.__file__),Path(rt.judge.__file__),
             Path(policy.receipts.__file__),Path(policy.browser.__file__),Path(policy.receipts.material.__file__),
             Path(rt.cross.__file__),Path(rt.cross.retained.__file__),test_file)
    return {f.relative_to(project).as_posix():sha(f) for f in files}


def seal_inputs():
    return {tag+"/"+file:sha(folder/file) for tag,folder in (("retained",rt.parent.OUT),("cross",previous.out))
            for file in ("PROTOCOL.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json","AUDIT.json")}


def prepare():
    assert len(previous.inputs()) == 184
    previous.checksum("STATE_FROZEN.json")
    previous.checksum("PREDICTIONS_FROZEN.json")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PROTOCOL.json",dict(code=pins(),source_seals=seal_inputs(),cohort=sha(b.entry.p.COHORT),
        primary="Source-origin vs informed-retry rule on retained80 across every one of the 184 reused public cases. Also show the predetermined 48/136 split, marginal scores, paired wins and losses, exact source and cost reproduction.",
        secondary="Independently apply the same frozen rule to the previously scored cross-format 79/184. Its Algorithm-Generated-64 regression and the form of its search output were examined in designing this method. Show that case separately from all other decisions. Only original source structure on the 48-case calibration subset and this exposed example were inspected in implementing the new rule.",
        discovery="Read strictly registered Python search calls and their ordered printed result lists, source-bound runtime exceptions, and genuine linked browser actions and feedback. Link consecutive actions with the same observed top result. A refined search needs at least two common URLs and a task identifier or two task terms. Preserve the exact intermediate action through longer chains. Distinct returned pages, ambiguous control flow and intervening actors can break a connection.",
        decision="A pre-existing input conflict or an original structured diagnosis of the first actual operation can support origin. An identical retry after an observed failure or explicit negative progress can support the next operator if the diagnosis identifies persistence. Simultaneous conflicting warrants retain the incumbent. Controls remove each warrant, require identical input and output or use chronology alone. Register selected source spans. The new rule adds zero model calls.",
        counterfactual="On every discovered original edge independently change the first return identity and keep both action texts fixed. A second edit changes a title, traceback preface or display footer while keeping the returned identity. Validate the edge disappears only on the first edit. These checks measure mechanism behavior and do not count as real benchmark predictions.",
        future_judgment="Prepare paired and direct JSON requests with identical user records for unique source pairs. At seed time only the seed may select the pair. Also measure admission after the retained decision under its actual remaining budget. Compare the exact underlying provider body and reservation. No unobserved provider answer is invented or scored.",
        budget="Exact parent charges, at most three post-seed requests and 200000 post-seed tokens each. For cross79 use its actual additional review requests and separate common calibration bank. The new deterministic adjudication has zero additional logical calls. Reconstruct responses offline and seal all predictions before official scoring.",
        arms=list(arms)))
    save(out/"PROTOCOL_FROZEN.json",dict(sha256=sha(out/"PROTOCOL.json")))


def verify():
    proto=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert proto["code"] == pins() and proto["source_seals"] == seal_inputs() and proto["cohort"] == sha(b.entry.p.COHORT)
    previous.checksum("STATE_FROZEN.json")
    previous.checksum("PREDICTIONS_FROZEN.json")
    return previous.inputs()


def replay(audit=False):
    items=verify()
    cross_records=load(previous.out/"PREDICTIONS.json")
    state=load(previous.out/"STATE.json")
    if audit:
        assert all(sha(out/k)==v for k,v in load(out/"PREDICTIONS_FROZEN.json").items())
        frozen=load(out/"PREDICTIONS.json")
    else:
        (out/"STARTED").open("x").close()
    predictions, interventions = [], []
    with ExitStack() as stack,tempfile.TemporaryDirectory(dir=out) as scratch:
        for name in ("connect","connect_ex"):
            stack.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Offline source experiment")))
        archive = b.B.Archive()
        source, reader = b.Evidence(archive), rt.cross.ArchiveViews()
        for i, ((row, old),cross_old) in enumerate(zip(items,cross_records,strict=True)):
            cid=row["case"]
            assert cid == old["case"] == cross_old["case"]
            public,seed,fee=archive.seed(row)
            b.entry.p.shown_to_seed(row,public,archive.seeds[cid])
            b.entry.native.reject_gold(public)
            b.entry.native.reject_gold(seed)
            gate=b.entry.p.Gate(archive,cid,False)
            initial,extra,tag=rt.cross.retained.run_case(row,public,seed,fee,Path(scratch)/cid,gate,source)
            assert {**initial,"added":extra,"route":tag} == old["arms"]["early_repair"]
            charges=gate.charges+extra
            current=initial["decision"]
            assert current == cross_old["base"] and charges == cross_old["charges"] and fee == cross_old["seed_charge"]
            if row["phase"] == "evaluation":
                cross=rt.cross.decide(row,public,seed,current,charges,state,"full",reader)
                assert cross == cross_old["arms"]["full"]
                by_views,added=cross["decision"],cross["added"]
            else:
                by_views,added=current,[]
                assert cross_old["arms"]["full"]["decision"] == current and cross_old["arms"]["full"]["added"] == []
            assert len(charges+added) <= 3 and sum(c["tokens"] for c in charges+added) <= 200000
            ops,routes=policy.paths(public)
            answers={a:rt.decision(cid,public,seed,current,routes,a) for a in policy.ARMS}
            answers["cross_then_full"]=rt.decision(cid,public,seed,by_views,routes,"full")
            answers.update(cross79=dict(decision=by_views),retained80=dict(decision=current),
                           frozen76=dict(decision=old["arms"]["frozen76"]["decision"]))
            seed_plan=rt.planning(public,seed,routes,[],archive.provider)
            final_plan=rt.planning(public,current,routes,charges,archive.provider)
            rec=dict(case=cid,phase=row["phase"],group=row["group"],base=current,arms=answers,seed_charge=fee,
                     charges=charges,cross_added=added,operation_counts=dict(Counter(o.kind for o in ops)),
                     paths=[p.export() for p in routes],seed_plan=seed_plan,final_plan=final_plan)
            if audit:
                assert rec==frozen[i]
                fresh=b.entry.p.Gate(archive,cid,False)
                single,bill=rt.run_case(row,public,seed,fee,Path(scratch)/(cid+"-single"),fresh,source)
                assert single == answers["full"] and bill == charges
                for name,ans in answers.items():
                    if name != "frozen76":
                        assert b.policy.bound(ans["decision"],b.registry(public))
                    mark=ans.get("citation")
                    if mark:
                        part=public["history"][mark["step"]]["content"][mark["start"]:mark["end"]]
                        assert policy.receipts.tr.digest(part)==mark["sha256"]
                interventions.extend(dict(case=cid,**v) for v in intervene.check(public,routes))
            predictions.append(rec)
    if not audit:
        save(out/"PREDICTIONS.json",predictions)
        save(out/"PREDICTIONS_FROZEN.json",{n:sha(out/n) for n in ("PREDICTIONS.json","PROTOCOL.json")})
        return
    save(out/"INTERVENTIONS.json",interventions)
    resources={}
    for name,use_extra in (("retained_or_primary",False),("cross_or_secondary",True)):
        calls=[c for r in predictions for c in (r["seed_charge"],*r["charges"],*(r["cross_added"] if use_extra else []))]
        resources[name]=dict(deployment_calls=len(calls),deployment_tokens=sum(c["tokens"] for c in calls))
    prefix=load(previous.out/"AUDIT.json")
    resources["cross_calibration"]=dict(calls=prefix["calibration_calls"],tokens=prefix["calibration_tokens"])
    planned={}
    for name in ("seed_plan","final_plan"):
        subset=[r[name] for r in predictions if r[name]]
        planned[name]=dict(packets=len(subset),both_fit=sum(all(v['fits'] for v in packet['plans'].values()) for packet in subset),
                            distinct_head_requests=sum(packet['plans']['paired']['request']!=packet['plans']['direct']['request'] for packet in subset))
    report=dict(passed=True,exact_parent_ledgers=184,reproduced_cross_cases=184,independent_primary_entries=184,
                resources=resources,prospective_requests=planned,operations=dict(sum((Counter(r["operation_counts"]) for r in predictions),Counter())),
                linked_paths=sum(len(r["paths"]) for r in predictions),linked_cases=sum(bool(r["paths"]) for r in predictions),
                interventions=len(interventions),intervention_cases=len({v["case"] for v in interventions}),
                interventions_sha256=sha(out/"INTERVENTIONS.json"),physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None,
                protocol_sha256=sha(out/"PROTOCOL.json"),predictions_sha256=sha(out/"PREDICTIONS.json"))
    save(out/"AUDIT.json",report)
    print(json.dumps({k:report[k] for k in ("operations","linked_paths","linked_cases","interventions","prospective_requests")}))


def score():
    items=verify()
    assert all(sha(out/n)==h for n,h in load(out/"PREDICTIONS_FROZEN.json").items())
    audit=load(out/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(out/"PREDICTIONS.json") and audit["interventions_sha256"]==sha(out/"INTERVENTIONS.json")
    sys.path.insert(0,str(rt.HERE.parent/"who_observed_requirements_20261118"))
    import score as grading
    records=load(out/"PREDICTIONS.json")
    data,_,_,scorer,summary=grading.benchmark(out,[r for r,_ in items],records,arms,"full","frozen76")
    for old in load(previous.out/"SCORES.json")["per_case"]:
        for a,k in (("retained80","retained80"),("cross79","full")):
            assert all(data[old["case"]]["arms"][a][m]==old["arms"][k][m] for m in ("actor","step","joint"))
    for group,s in summary.items():
        subset=[r for r in data.values() if group in ("all",r["phase"],r["group"])]
        s["vs_retained80"]={a:grading.pairs(subset,a,"retained80") for a in policy.ARMS}
        s["vs_cross79"]=grading.pairs(subset,"cross_then_full","cross79")
        s["vs_cross_except_exposed"]=grading.pairs([v for v in subset if v["case"] != "Algorithm-Generated-64"],"cross_then_full","cross79")
    save(out/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(out/"AUDIT.json")))
    save(out/"DONE.json",dict(passed=True,score_sha256=sha(out/"SCORES.json"),audit_sha256=sha(out/"AUDIT.json")))
    print(json.dumps(dict(all_joint={a:v["joint"] for a,v in summary["all"]["arms"].items()},
                     primary=summary["all"]["vs_retained80"]["full"],secondary=summary["all"]["vs_cross79"])))


if __name__=="__main__":
    options={"prepare":prepare,"predict":replay,"audit":lambda:replay(True),"score":score}
    arg=argparse.ArgumentParser()
    arg.add_argument("phase",choices=options)
    options[arg.parse_args().phase]()
