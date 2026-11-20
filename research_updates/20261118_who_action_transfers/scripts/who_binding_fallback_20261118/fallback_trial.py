"""Compare sufficient local repairs and independent recovery under the same per-case caps."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

import fallback as f

b=f.b
OUT=b.B.PROJECT/"runs/who_binding_fallback184_20261118_01"
sha,load,save=b.sha,b.load,b.save


def pins():
    return {p.relative_to(b.B.PROJECT).as_posix():sha(p) for p in
            (Path(__file__),Path(f.__file__),Path(b.__file__),Path(b.policy.__file__))}


def prepare():
    rows=b.verify()
    a=load(b.OUT/"AUDIT.json")
    assert a["passed"] and len(rows)==184 and a["predictions_sha256"]==sha(b.OUT/"PREDICTIONS.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),cohort=sha(b.entry.p.COHORT),code=pins(),arms=list(f.ARMS),
        prior=sha(b.OUT/"PREDICTIONS.json"),prior_audit=sha(b.OUT/"AUDIT.json"),
        primary="early_repair against the preceding full 79/184 policy and the frozen 78/184 reference. "
                "All 184 cases, official joint plus marginals, paired results and realized per-case resources.",
        policy="Retain every authenticated pair. For a known step with a speaker conflict prefer a source-supported "
               "local alternative; if unavailable, read the speaker from that exact step. For a missing answer "
               "reuse a valid, text-supported initial diagnosis when available. Otherwise recover using budgeted "
               "independent historical model views. An unbound or truncated pair alone cannot establish responsibility.",
        contrasts="Compare the same projection after an unrestricted corroboration attempt, use just the first "
                  "independent view in the economical policy, project known steps alone, or drop final projection. "
                  "Every actual request must be a member of the earlier admissible per-case receipt sequence.",
        exposure="Post-hoc exploratory design. The two previous 79/184 conditions improved different cases in this "
                 "same public development cohort. Their discordances were inspected before specifying this policy. "
                 "The decision rule reads only source availability, speaker binding and model evidence, with no "
                 "case list or correctness input. The old evaluation suffix has previously been inspected.",
        controls="Freeze predictions before applying the evaluator. Reopen each of the three final policies separately "
                 "from the original seed and model receipts. Labels never enter a read, routing or registration decision."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    p=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert pins()==p["code"] and sha(b.entry.p.COHORT)==p["cohort"]
    assert sha(b.OUT/"PREDICTIONS.json")==p["prior"] and sha(b.OUT/"AUDIT.json")==p["prior_audit"]
    return b.verify()


def execute(audit):
    rows=verify()
    original=load(b.OUT/"PREDICTIONS.json")
    if audit:
        assert all(sha(OUT/n)==h for n,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
        frozen=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    records=[]
    with ExitStack() as guards,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for key in ("connect","connect_ex"):
            guards.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline assurance")))
        archive=b.B.Archive()
        source=b.Evidence(archive)
        independent=b.Evidence(archive) if audit else None
        for i,(row,old) in enumerate(zip(rows,original,strict=True)):
            cid=row["case"]
            assert cid==old["case"]
            public,seed,fee=archive.seed(row)
            b.entry.p.shown_to_seed(row,public,archive.seeds[cid])
            gate=b.entry.p.Gate(archive,cid,False)
            v76=b.entry.parent.run_case(cid,public,seed,Path(scratch)/cid,gate)["decision"]
            base=b.parent.decide(cid,public,seed,v76,["phase_aware"])["phase_aware"]["decision"]
            assert base==old["base"] and fee==old["seed_charge"] and gate.charges==old["charges"]
            answers={}
            for arm in f.ARMS:
                raw=v76 if arm=="frozen76" else base
                result,extra,route=f.decide(row,public,seed,raw,gate.charges,fee,source,arm)
                assert extra==old["additional"][:len(extra)]
                charges=gate.charges+extra
                assert len(charges)<=3 and sum(c["tokens"] for c in charges)<=200000
                if arm=="no_projection":
                    assert extra==old["additional"] and result==old["arms"]["full"]
                if arm=="supported_then_project":
                    assert extra==old["additional"]
                answers[arm]={**result,"route":route,"added":extra}
            rec=dict(case=cid,group=row["group"],phase=row["phase"],base=base,seed_charge=fee,
                     charges=gate.charges,arms=answers,initial=old["proof"]["initial"])
            if audit:
                assert rec==frozen[i],cid
                for arm in ("supported_then_project","early_repair","one_read"):
                    separate=b.entry.p.Gate(archive,cid,False)
                    answer,extra,route=f.run_case(row,public,seed,fee,Path(scratch)/(cid+arm),separate,independent,arm)
                    assert {**answer,"added":extra,"route":route}==answers[arm] and separate.charges==gate.charges
                    d=answer["decision"]
                    assert d is None or b.policy.bound(d,b.registry(public))
                    cite=answer["citation"]
                    if cite:
                        text=public["history"][cite["step"]]["content"][cite["start"]:cite["end"]]
                        assert b.policy.transfers.digest(text)==cite["sha256"]
            records.append(rec)
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PREDICTIONS.json","PROTOCOL.json")})
        print("Sealed every source-bound policy for 184 cases.")
        return
    resources={}
    for a in f.ARMS:
        post=[r["charges"]+r["arms"][a]["added"] for r in records]
        resources[a]=dict(calls=len(records)+sum(len(g) for g in post),
              tokens=sum(r["seed_charge"]["tokens"] for r in records)+sum(c["tokens"] for g in post for c in g),
              resolved=sum(r["arms"][a]["decision"] is not None for r in records),
              routes=dict(Counter(r["arms"][a]["route"] for r in records)))
    data=dict(passed=True,n=len(records),exact_parent_ledgers=184,verified_three_per_case=184,resources=resources,
            protocol_sha256=sha(OUT/"PROTOCOL.json"),predictions_sha256=sha(OUT/"PREDICTIONS.json"),physical_new_calls=0,
            new_cost_cny=0,historical_billed_cny=None)
    save(OUT/"AUDIT.json",data)
    print(json.dumps(resources))


def grade():
    rows=verify()
    assert all(sha(OUT/n)==h for n,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
    aud=load(OUT/"AUDIT.json")
    assert aud["passed"] and aud["verified_three_per_case"]==len(rows) and aud["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    sys.path.insert(0,str(f.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    records=load(OUT/"PREDICTIONS.json")
    data,_,_,scorer,summary=official.benchmark(OUT,rows,records,f.ARMS,"early_repair","frozen76")
    for it in load(b.OUT/"SCORES.json")["per_case"]:
        assert all(data[it["case"]]["arms"]["no_projection"][k]==it["arms"]["full"][k] for k in ("actor","step","joint"))
    for name,g in summary.items():
        items=[r for r in data.values() if name in ("all",r["phase"],r["group"])]
        g["vs_frozen76"]=g.pop("vs_parent")
        g["vs_parent"]={a:official.pairs(items,a,"parent") for a in f.ARMS if a!="parent"}
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
         predictions_sha256=aud["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print(json.dumps(dict(arms=summary["all"]["arms"],paired_vs78=summary["all"]["vs_parent"]["early_repair"],
                          paired_vs79=summary["all"]["primary_vs"]["no_projection"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase=="prepare":
        prepare()
    elif phase=="score":
        grade()
    else:
        execute(phase=="audit")
