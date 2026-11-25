"""Evaluate the complementary intervention on the entire frozen 184-case cohort."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import tempfile

import reopen as u
import recall_study as parent

s,e,p=u.s,u.e,u.p
OUT=s.ROOT/"runs/who_reopened_review184_20261118_01"
load,save,sha=s.load,s.save,s.sha


def pins():
    return {f.relative_to(s.ROOT).as_posix():sha(f) for f in (Path(__file__),Path(u.__file__))}


def prepare():
    rows=parent.verify()
    assert len(rows)==184 and load(parent.OUT/"DONE.json")["score_sha256"]==sha(parent.OUT/"SCORES.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),code=pins(),cohort=sha(p.b.entry.p.COHORT),
        parent_score_sha256=sha(parent.OUT/"SCORES.json"),parent_protocol_sha256=sha(parent.OUT/"PROTOCOL.json"),
        arms=list(u.ARMS),partial=u.PARTIAL,primary="reopen_expanded versus retained80. Keep the originally active cases' "
        "actual responses and decisions unchanged by design. Open only if the original public seed triggers its repeated-state skip.",
        contrasts="Use expanded versus compact proposal, restrict reopening to an observed omitted link, or use the original terminal-based "
                  "final reviewer on the compact proposal. The expanded plus terminal-based condition may emit previously unseen final requests. "
                  "For that condition expose every outstanding request and known prefix; use worst/best binary score bounds over ALL missing cases.",
        planner="Calibration compares real compact and expanded routes on eligible cases only. Rank Reader evidence 2 for a terminal-supported directed edge, "
                "1 for a directed edge, 0 otherwise. Preserved handoffs score zero. Learn separately with/without a missing-source mark. "
                "Skip below two cases with usable evidence, otherwise use compact unless expansion has a two-vote net margin. Freeze for the suffix.",
        exposure="Follow-up specified after seeing the source-guided primary lose one of 184 and unconditional expansion gain four/lose eight. "
                 "Published prior ablation indicated the single regression remained when skipping all reopening. No new case list, official answer or "
                 "model correctness is an inference or training input. All 184 cases have development exposure.",
        budget="One seed, at most three additional calls, 200000 post-seed used plus reserved tokens. Full wire hashes and physical receipts required. "
               "Conditional historical replay; no new remote calls."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    protocol=load(OUT/"PROTOCOL.json")
    assert load(OUT/"PROTOCOL_FROZEN.json")["sha256"]==sha(OUT/"PROTOCOL.json") and protocol["code"]==pins()
    assert protocol["parent_score_sha256"]==sha(parent.OUT/"SCORES.json") and protocol["parent_protocol_sha256"]==sha(parent.OUT/"PROTOCOL.json")
    return parent.verify()


def deploy(row,public,path,bank,arm,state=None):
    return u.run(row,public,path,bank,arm,state if arm=="learned" and row["phase"]=="evaluation" else None)


def train(rows,folder,bank):
    samples=[]
    fees={}
    for row in rows:
        if row["phase"]!="calibration":
            continue
        public=s.public_case(row)
        actual={}
        for key in ("compact","expanded"):
            result=deploy(row,public,folder/row["case"]/key,bank,"reopen_"+key)
            if not result["closed"]:
                break
            actual[key]=result
        if not actual:
            continue
        samples.append(dict(case=row["case"],stratum=actual["expanded"]["stratum"],
            compact=actual["compact"]["quality"],expanded=actual["expanded"]["quality"]))
        fees[row["case"]]={k:[v["seed_charge"],*v["charges"]] for k,v in actual.items()}
    return dict(samples=samples,charges=fees,state=u.learn(samples))


def execute(audit):
    rows=verify()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        frozen=load(OUT/"PREDICTIONS.json")
        prior=s.frozen()
    with s.offline(),tempfile.TemporaryDirectory(dir=u.HERE) as tmp:
        path=Path(tmp)
        source=parent.ProposalSources()
        bank=parent.wire_audit.PhysicalBytes(source) if audit else source
        cal=train(rows,path/"train",bank)
        if audit:
            assert cal==load(OUT/"CALIBRATION.json")
            assert load(OUT/"STATE_FROZEN.json")["state_sha256"]==e.core.digest(cal["state"])
        else:
            save(OUT/"CALIBRATION.json",cal)
            save(OUT/"STATE_FROZEN.json",dict(calibration_sha256=sha(OUT/"CALIBRATION.json"),state_sha256=e.core.digest(cal["state"])))
        publics=[s.public_case(r) for r in rows]
        records=[]
        from contextlib import nullcontext
        p.prepare.cache_clear()
        with (parent.wire_audit.file_boundary() if audit else nullcontext()):
            for index,(row,public) in enumerate(zip(rows,publics,strict=True)):
                out={a:deploy(row,public,path/row["case"]/a,bank,a,cal["state"]) for a in (*u.ARMS,u.PARTIAL)}
                r=dict(case=row["case"],phase=row["phase"],group=row["group"],base=out["retained80"]["decision"],arms=out)
                if audit:
                    assert r==frozen[index]
                    prev=prior[index]["arms"]["retained80"]
                    ref=out["retained80"]
                    fields=("decision","citation","status","charges","seed_charge")
                    assert all(ref[k]==prev[k] for k in fields)
                    for name,v in out.items():
                        if not ref["closed"]:
                            assert all(ref[k]==v[k] for k in fields)
                        used=0
                        for fee in v["charges"]:
                            assert used+fee["reserve"]<=u.io.POST_TOKENS and fee["tokens"]<=fee["reserve"]
                            used+=fee["tokens"]
                        assert len(v["charges"])<=3
                        if "pending" in v:
                            assert name==u.PARTIAL and v["pending"]["request"] not in bank.table and used+v["pending"]["reserve"]<=u.io.POST_TOKENS
                records.append(r)
    if not audit:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json","CALIBRATION.json","STATE_FROZEN.json")})
        print("Sealed full cohort with explicit unsupported wire slots.")
        return
    resources={}
    for name in (*u.ARMS,u.PARTIAL):
        values=[r["arms"][name] for r in records]
        fees=[f for v in values for f in [v["seed_charge"],*v["charges"]]]
        resources[name]=dict(calls=len(fees),tokens=sum(v["tokens"] for v in fees),pending=sum("pending" in v for v in values),
            routes=dict(Counter(v["route"] for v in values)),heads=dict(Counter(v["head"] for v in values if v["head"])),
            changed=sum(v["decision"]!=r["base"] for r,v in zip(records,values) if "decision" in v))
    warm={c["request"] for r in records if r["phase"]=="calibration" for c in
          [r["arms"]["reopen_expanded"]["seed_charge"],*r["arms"]["reopen_expanded"]["charges"]]}
    train_fees={f["request"]:f["tokens"] for arms in cal["charges"].values() for seq in arms.values() for f in seq}
    save(OUT/"AUDIT.json",dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),protocol_sha256=sha(OUT/"PROTOCOL.json"),
        predictions_sha256=sha(OUT/"PREDICTIONS.json"),resources=resources,eligible=sum(v["arms"]["retained80"]["closed"] for v in records),
        training=dict(unique_calls=len(train_fees),tokens=sum(train_fees.values()),additional_to_regular_warmup=len(train_fees.keys()-warm),
                      additional_tokens=sum(train_fees[k] for k in train_fees.keys()-warm)),physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None))
    print("Reproduced every completed and pending path.")


def grade():
    rows=verify()
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    records=load(OUT/"PREDICTIONS.json")
    for v,old in zip(records,load(s.predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert v["case"]==old["case"]
        v["arms"]["frozen76"]=dict(decision=old["arms"]["frozen76"]["decision"])
    sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    missing=[r for r in records if "pending" in r["arms"][u.PARTIAL]]
    arms=(*u.ARMS,*(() if missing else (u.PARTIAL,)),"frozen76")
    data,gold,parser,scorer,summary=official.benchmark(OUT,rows,records,arms,"reopen_expanded","frozen76")
    for group,v in summary.items():
        subset=[r for r in data.values() if group in ("all",r["phase"],r["group"])]
        v["vs_retained80"]={name:official.pairs(subset,name,"retained80") for name in arms if name!="retained80"}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        decoded=official.exported(parser,Path(tmp),"completed_path",rows,{v["case"]:v["arms"][u.PARTIAL].get("decision") for v in records})
        eligible=[r for r in records if "pending" not in r["arms"][u.PARTIAL]]
        correct=sum((decoded[r["case"]].get("predicted_agent"),decoded[r["case"]].get("predicted_step"))==tuple(gold[r["case"]]) for r in eligible)
    save(OUT/"WIRE_COVERAGE.json",dict(condition=u.PARTIAL,completed=len(eligible),completed_joint=correct,total=len(rows),
        joint_lower=correct,joint_upper=correct+len(missing),missing=[dict(case=v["case"],**v["arms"][u.PARTIAL]["pending"]) for v in missing],
        interpretation="Range on all 184 cases, with no substituted or inferred missing replies. Completed-case accuracy alone is not the full condition."))
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
            predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json"),coverage_sha256=sha(OUT/"WIRE_COVERAGE.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({a:v["joint"] for a,v in summary["all"]["arms"].items()},dict(missing=len(missing),lower=correct,upper=correct+len(missing)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase=cli.parse_args().phase
    if phase in ("predict","audit"):
        execute(phase=="audit")
    elif phase=="score":
        grade()
    else:
        prepare()
