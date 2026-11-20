"""Repeat the predeclared budget and blinded-reader comparison on whole-question partitions."""
import argparse
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile

# Earlier frozen studies also import a top-level module named trial.
spec=importlib.util.spec_from_file_location("who_third_blind_trial",Path(__file__).with_name("trial.py"))
trial=importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)

runner, nom, cohort, s = trial.runner, trial.nom, trial.cohort, trial.s
sha, save, load = s.sha, s.save, s.load
OUT = s.ROOT/"runs/who_third_blind_group184_20261118_01"
DESIGNS = ("closest","hash_a","hash_b")
RULES = ("retain","anchored","coordinate","exclusive")
RESERVES = {"spare":0, "eighth":8}


def sources():
    return dict(code={Path(__file__).resolve().relative_to(s.ROOT).as_posix():sha(Path(__file__))},
                policy=sha(trial.OUT/"PROTOCOL.json"), assignments=sha(cohort.COST_REF/"PARTITIONS.json"),
                identity=sha(cohort.ids.OUT/"FAMILIES.json"), reference=sha(cohort.COST_REF/"PREDICTIONS.json"))


def prepare():
    rows,caps=trial.verify()
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(**sources(), n=len(rows), caps=caps, designs=DESIGNS, reserves=RESERVES, rules=RULES,
        primary="eighth_anchored",design="Original upstream question identifiers stay on one side. All three prespecified partitions and both budgets run from empty ledgers, including seeds and calibration. A primary reserve debits one eighth of both remaining resources after all seeds. Confirm the offered third candidate with the indexed full-trajectory diagnosis and an authored witness. Include a zero-reserve comparator and a retained-native and coordinate-only output on the exact same requests. These partitions reassign development examples and do not create independent tests."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    rows,caps=trial.verify()
    p=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and p["caps"]==caps
    assert all(p[k]==v for k,v in sources().items())
    return rows,caps


def execute(audit):
    rows,caps=verify()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    pubs={r["case"]:s.public_case(r) for r in rows}
    tasks={r["case"]:r["family"] for r in load(cohort.ids.OUT/"FAMILIES.json")}
    labels=load(cohort.COST_REF/"PARTITIONS.json")
    prior=load(cohort.COST_REF/"PREDICTIONS.json")
    original_schedule=load(cohort.COST_REF/"SCHEDULES.json")
    result, schedules={},{}
    with s.offline(),tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
        source=nom.a.parent.parent.ProposalSources()
        bank=trial.wire.PhysicalBytes(source) if audit else source
        binding=sha(OUT/"PROTOCOL.json")
        with (trial.wire.file_boundary() if audit else nullcontext()):
            for design in DESIGNS:
                order=[dict(r,phase=labels[design][r["case"]]) for r in rows]
                task_sets=[{tasks[r["case"]] for r in order if r["phase"]==phase} for phase in runner.PHASES]
                assert task_sets[0].isdisjoint(task_sets[1])
                targets={r["case"]:r for r in prior[design]}
                rec={r["case"]:dict(case=r["case"],group=r["group"],phase=r["phase"],arms={},paths={},receipts={}) for r in order}
                schedules[design]={}
                for name,rem in RESERVES.items():
                    cells,sch=runner.execute(order,pubs,lambda _:bank,Path(tmp)/design/name,caps,binding,rem,"indexed",RULES)
                    schedules[design][name]=sch
                    for c,v in cells.items():
                        entry=rec[c]
                        if name=="spare":
                            old=targets[c]
                            fees=trial.strip_read(v)
                            assert v["base"]==old["arms"]["terminal_rejection"]["decision"]
                            assert fees==[old["receipts"][key] for key in old["arms"]["online"]["requests"]]
                            entry["base"]=v["base"]
                            entry["arms"]["reference83"]=dict(decision=v["base"])
                        for f in v["charges"]:
                            assert entry["receipts"].setdefault(f["request"],f)==f
                        entry["paths"][name]=dict(status=v["status"],fees=[f["request"] for f in v["charges"]],
                                                  assessment=v["assessment"])
                        entry["arms"].update({name+"_"+rule:decision for rule,decision in v["arms"].items()})
                    if name=="spare":
                        for phase in runner.PHASES:
                            old=original_schedule[design]["online"][phase]
                            assert sch[phase]["native"]==old["final"] and sch[phase]["opening_order"]==old["opening_order"]
                result[design]=list(rec.values())
                print("audited" if audit else "predicted",design,flush=True)
    if audit:
        assert load(OUT/"PREDICTIONS.json")==result and load(OUT/"SCHEDULES.json")==schedules
        save(OUT/"AUDIT.json",dict(passed=True,exact_parent_ledgers=len(rows),partitions=len(DESIGNS),
             reference_case_ledgers_verified=len(DESIGNS)*len(rows),new_remote_calls=0,new_cost_cny=0,
             predictions_sha256=sha(OUT/"PREDICTIONS.json"),protocol_sha256=binding))
    else:
        save(OUT/"PREDICTIONS.json",result)
        save(OUT/"SCHEDULES.json",schedules)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json","SCHEDULES.json")})


def grade():
    rows,_=verify()
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    sets=load(OUT/"PREDICTIONS.json"); old=load(s.predecessor.OUT/"PREDICTIONS.json")
    results={}
    official=nom.fixed.official_parser()
    for design,records in sets.items():
        reordered=[dict(r,phase=x["phase"]) for r,x in zip(rows,records,strict=True)]
        for r,o in zip(records,old,strict=True):
            assert r["case"]==o["case"]
            r["arms"]["frozen76"]=dict(decision=o["arms"]["frozen76"]["decision"])
        dest=OUT/("official_"+design);dest.mkdir(exist_ok=True)
        detailed,_,_,pin,summary=official.benchmark(dest,reordered,records,list(records[0]["arms"]),"eighth_anchored","frozen76")
        results[design]=dict(summary=summary,per_case=list(detailed.values()))
        print(design,{k:summary["evaluation"]["arms"][k]["joint"] for k in ("reference83","eighth_retain","eighth_anchored","spare_anchored")},flush=True)
    save(OUT/"SCORES.json",dict(passed=True,designs=results,official_scorer_sha256=pin,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=cli.parse_args().stage
    if stage in ("predict","audit"):
        execute(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
