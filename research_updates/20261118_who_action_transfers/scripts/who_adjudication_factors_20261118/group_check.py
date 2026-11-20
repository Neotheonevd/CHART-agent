"""Check the new pair-oriented reviewer on each of the previously frozen native-task-isolated partitions."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import tempfile

import cohort
import two_sided as strategy

s,a,ids=cohort.s,cohort.a,cohort.ids
load,save,sha=cohort.load,cohort.save,cohort.sha
OUT=s.ROOT/"runs/who_two_sided_groupcheck184_20261118_01"
PARTS=("closest","hash_a","hash_b")
MODES=("reference83","paired_terminal","all_pairs")


def prepare():
    rows,caps=strategy.verify()
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),caps=caps,arms=list(MODES),partitions=list(PARTS),
        code={Path(__file__).resolve().relative_to(s.ROOT).as_posix():sha(Path(__file__))},
        method=sha(strategy.OUT/"PROTOCOL.json"),assignments=sha(cohort.COST_REF/"PARTITIONS.json"),
        prior=sha(cohort.COST_REF/"PREDICTIONS.json"),ids=sha(ids.OUT/"FAMILIES.json"),
        design="Before reading either candidate's full score on the original split, register three frozen upstream-question-disjoint splits. Each has 48 calibration and 136 evaluation trajectories with identical team quotas and original caps. Start each arm from a fresh ledger. The primary two-sided terminal route and always-direct-on-quotable-pairs control operate in evaluation only, with the stronger reference as their calibration and control. Score full and evaluation subsets individually, and compare by case. No new independent dataset is implied."))
    save(OUT/"PROTOCOL_FROZEN.json",{"sha256":sha(OUT/"PROTOCOL.json")})


def verify():
    rows,caps=strategy.verify()
    p=load(OUT/"PROTOCOL.json")
    assert list(p["code"].values())==[sha(Path(__file__))] and p["method"]==sha(strategy.OUT/"PROTOCOL.json")
    assert p["assignments"]==sha(cohort.COST_REF/"PARTITIONS.json") and p["prior"]==sha(cohort.COST_REF/"PREDICTIONS.json")
    assert p["ids"]==sha(ids.OUT/"FAMILIES.json") and sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return rows,caps


def run(audit):
    rows,caps=verify()
    publics={r["case"]:s.public_case(r) for r in rows}
    parts=load(cohort.COST_REF/"PARTITIONS.json")
    old=load(cohort.COST_REF/"PREDICTIONS.json")
    prior_schedules=load(cohort.COST_REF/"SCHEDULES.json")
    families={r["case"]:r["family"] for r in load(ids.OUT/"FAMILIES.json")}
    binding=sha(OUT/"PROTOCOL.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    runner=strategy.native_runner()
    result,schedules,phases={},{},{}
    with s.offline(),tempfile.TemporaryDirectory(dir=strategy.rules.HERE) as tmp:
        src=a.parent.parent.ProposalSources()
        bank=cohort.fixed.wire.PhysicalBytes(src) if audit else src
        with (cohort.fixed.wire.file_boundary() if audit else nullcontext()):
            for design in PARTS:
                revised=[dict(r,phase=parts[design][r["case"]]) for r in rows]
                groups=[{families[r["case"]] for r in revised if r["phase"]==phase} for phase in cohort.PHASES]
                assert groups[0].isdisjoint(groups[1])
                items={r["case"]:dict(case=r["case"],group=r["group"],phase=r["phase"],receipts={},arms={}) for r in revised}
                baselines={r["case"]:r for r in old[design]}
                schedules[design],phases[design]={},{}
                for mode in MODES:
                    selected=strategy.rules.DEFAULT if mode=="reference83" else mode
                    cells,lane,phase=runner.run_arm(revised,publics,bank,Path(tmp)/design/mode,caps,binding,mode,(selected,False,False))
                    schedules[design][mode],phases[design][mode]=lane,phase
                    assert lane["calibration"]==prior_schedules[design]["online"]["calibration"]
                    if mode=="reference83":
                        assert lane==prior_schedules[design]["online"]
                    for case,v in cells.items():
                        r=items[case]
                        keys=[f["request"] for f in v["charges"]]
                        if r["phase"]=="calibration" or mode=="reference83":
                            target=baselines[case]
                            assert v["decision"]==target["arms"]["terminal_rejection"]["decision"]
                            assert keys==target["arms"]["online"]["requests"]
                            assert all(target["receipts"][fee["request"]]==fee for fee in v["charges"])
                        for fee in v["charges"]:
                            assert r["receipts"].setdefault(fee["request"],fee)==fee
                        r["arms"][mode]=dict(decision=v["decision"],promoted=bool(v["diagnosis"].get("promoted")),fees=keys)
                        if mode=="reference83":
                            r["base"]=v["decision"]
                result[design]=list(items.values())
                print("audited" if audit else "predicted",design,flush=True)
    if audit:
        assert result==load(OUT/"PREDICTIONS.json") and schedules==load(OUT/"SCHEDULES.json") and phases==load(OUT/"PHASES.json")
        save(OUT/"AUDIT.json",dict(passed=True,exact_parent_ledgers=184,reference_schedules_verified=len(PARTS),
            new_remote_calls=0,new_cost_cny=0,protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))
    else:
        save(OUT/"PREDICTIONS.json",result)
        save(OUT/"SCHEDULES.json",schedules)
        save(OUT/"PHASES.json",phases)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json","SCHEDULES.json","PHASES.json")})


def grade():
    rows,_=verify()
    all_rows=load(OUT/"PREDICTIONS.json")
    phases=load(OUT/"PHASES.json")
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    refs=load(s.predecessor.OUT/"PREDICTIONS.json")
    official=cohort.fixed.official_parser()
    results={}
    for design,records in all_rows.items():
        revised=[dict(row,phase=r["phase"]) for row,r in zip(rows,records,strict=True)]
        for r,previous in zip(records,refs,strict=True):
            assert r["case"]==previous["case"]
            r["arms"]["frozen76"]=dict(decision=previous["arms"]["frozen76"]["decision"])
        complete=[mode for mode,v in phases[design].items() if v["evaluation"]["status"]=="complete"]
        folder=OUT/("official_"+design)
        folder.mkdir(exist_ok=True)
        data,_,_,pin,summary=official.benchmark(folder,revised,records,(*complete,"frozen76"),"reference83","frozen76")
        results[design]=dict(summary=summary,per_case=list(data.values()),completed=complete,
            activated={mode:sum(r["arms"][mode]["promoted"] for r in records) for mode in complete})
    save(OUT/"SCORES.json",dict(passed=True,designs=results,official_scorer_sha256=pin,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({d:{m:v["summary"]["evaluation"]["arms"][m]["joint"] for m in v["completed"]} for d,v in results.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=cli.parse_args().stage
    if stage in ("predict","audit"):
        run(stage=="audit")
    else:
        {"prepare":prepare,"score":grade}[stage]()
