"""Run true slot substitutions against the same-budget native planner in four task assignments."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import tempfile

import replace_slot as method

trial, runner, a, cohort = method.trial, method.runner, method.a, method.cohort
s = trial.s
load,save,sha=s.load,s.save,s.sha
OUT=s.ROOT/"runs/who_blind_slot184_20261118_02"
PARTS=("original","closest","hash_a","hash_b")


def pins():
    return {p.resolve().relative_to(s.ROOT).as_posix():sha(p) for p in
            (Path(__file__),Path(method.__file__),Path(runner.__file__),Path(method.policy.__file__),
             Path(a.__file__),Path(a.budget.__file__),Path(cohort.grouped_trial.__file__),Path(__file__).with_name("test_slot.py"))}


def prepare():
    rows,caps=trial.verify()
    assert load(trial.OUT/"DONE.json")["passed"]
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),caps=caps,code=pins(),conditions=method.CONDITIONS,
        primary="paid_final",partitions=list(PARTS),prior=sha(trial.OUT/"SCORES.json"),
        revision="First frozen implementation stopped in the untouched reference path before producing predictions. The new adapter protects the native checkpoint row and uses a separate public case handle. Conditions and scope are unchanged.",
        partitions_digest=sha(cohort.COST_REF/"PARTITIONS.json"),reference=sha(cohort.COST_REF/"PREDICTIONS.json"),
        design="Prospective follow-up on reused data after the oversized diagnostic panel reached 84 with a single indexed full read and open source-grounded nomination. The identities of that panel's two wins and one loss have previously been scored. No identity, correctness, subsequent bill, archive availability or future candidate enters the policy. All 184 cases remain in every partition.",
        dispatch="On the primary path replace a final request which the unmodified rules would actually send and which is admissible on this live prefix. Decide before dispatch using a trace-authored third option generated solely from already available seed/proposal; the prior final choice is unknown. Ask the candidate-blind numbered full-trajectory prompt only if its own complete reservation fits. For two alternatives also replace the earlier paid Reader, or the first paid proposer using seed text alone. A separate arm adds a read only at a final phase already pruned by native evidence. That arm displaces no paid request locally. Unaffordable substitutes fall through to the original path. No extra scheduled reserve.",
        selection="Primary allows any independently named actor and step with a bound phrase or literal inside its authored action. Comparators insist on the pre-offered third coordinate, retain the current native incumbent despite the same newly earned read, or use a presentation without printed numbers. All selected sources must pass the native registrar before subsequent original ownership and terminal attribution run. The updated physical charges and evidence feed the actual online scheduler.",
        verification="Re-run the original assignment and three pre-existing whole-question-isolated assignments from empty ledgers. The primary, its paid-but-retained comparator, and the original reference run in all four. Verify the reference decisions and ordered fees against the older physical runs. Where the original consumed the same case prefix and reached the intended next request, check the exact digest and reservation of the displaced native body against that receipt. Report other prefixes separately."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    rows,caps=trial.verify()
    p=load(OUT/"PROTOCOL.json")
    assert p["code"]==pins() and p["caps"]==caps and p["prior"]==sha(trial.OUT/"SCORES.json")
    assert p["partitions_digest"]==sha(cohort.COST_REF/"PARTITIONS.json") and p["reference"]==sha(cohort.COST_REF/"PREDICTIONS.json")
    assert load(OUT/"PROTOCOL_FROZEN.json")["sha256"]==sha(OUT/"PROTOCOL.json")
    return rows,caps


def verify_displacement(event,fees,baseline):
    if not event or event["status"]!="replaced":
        return None
    n=event["entered_at"]
    assert fees[n]["request"]==event["request"] and fees[n]["response"]==event["response"] and fees[n]["stage"] in ("indexed","original")
    assert len(fees)<=4 and sum(f["tokens"] for f in fees[1:])<=a.io.POST_TOKENS
    if event["previously_pruned"]:
        assert event["original"] is None
        return "native_request_pruned"
    if len(baseline)<=n or fees[:n]!=baseline[:n]:
        return "different_native_prefix_or_early_stop"
    assert baseline[n]["stage"]==event["stage"] and baseline[n]["request"]==event["original"]
    assert baseline[n]["reserve"]==event["displaced_reserve"]
    return "exact_native_request"


def execute(audit):
    rows,caps=verify()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    pubs={r["case"]:s.public_case(r) for r in rows}
    assignments=load(cohort.COST_REF/"PARTITIONS.json")
    ids={r["case"]:r["family"] for r in load(cohort.ids.OUT/"FAMILIES.json")}
    old=load(cohort.COST_REF/"PREDICTIONS.json")
    old_schedules=load(cohort.COST_REF/"SCHEDULES.json")
    binding=sha(OUT/"PROTOCOL.json")
    all_rec,all_schedule,provenance={},{},{}
    with s.offline(),tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
        src=a.parent.parent.ProposalSources()
        bank=trial.wire.PhysicalBytes(src) if audit else src
        with (trial.wire.file_boundary() if audit else nullcontext()):
            for design in PARTS:
                order=rows if design=="original" else [dict(r,phase=assignments[design][r["case"]]) for r in rows]
                if design!="original":
                    pools=[{ids[r["case"]] for r in order if r["phase"]==phase} for phase in runner.PHASES]
                    assert pools[0].isdisjoint(pools[1])
                rec={r["case"]:dict(case=r["case"],phase=r["phase"],group=r["group"],arms={},receipts={}) for r in order}
                baseline={r["case"]:r for r in old[design]}
                modes=method.CONDITIONS if design=="original" else ("reference83","paid_final","paid_final_keep")
                all_schedule[design],provenance[design]={},{}
                for name in modes:
                    cells,sch=method.execute(name,order,pubs,lambda _:bank,Path(tmp)/design/name,caps,binding)
                    if name=="reference83":
                        assert sch==old_schedules[design]["online"]
                    tally=Counter()
                    for c,v in cells.items():
                        row=rec[c];orig=baseline[c]
                        old_fees=[orig["receipts"][k] for k in orig["arms"]["online"]["requests"]]
                        if name=="reference83":
                            assert v["decision"]==orig["arms"]["terminal_rejection"]["decision"] and v["charges"]==old_fees
                            row["base"]=v["decision"]
                        proof=verify_displacement(v["event"],v["charges"],old_fees)
                        if proof:
                            tally[proof]+=1
                        for fee in v["charges"]:
                            assert row["receipts"].setdefault(fee["request"],fee)==fee
                        row["arms"][name]=dict(decision=v["decision"],fees=[f["request"] for f in v["charges"]],event=v["event"],
                                              native_source_check=proof)
                    all_schedule[design][name]=sch
                    provenance[design][name]=dict(tally)
                    print("audited" if audit else "ran",design,name,flush=True)
                all_rec[design]=list(rec.values())
    artifacts={"PREDICTIONS.json":all_rec,"SCHEDULES.json":all_schedule,"DISPLACEMENT.json":provenance}
    if audit:
        assert all(load(OUT/k)==v for k,v in artifacts.items())
        save(OUT/"AUDIT.json",dict(passed=True,exact_parent_ledgers=len(rows),reference_ledgers=4*len(rows),
            physically_rerun_workflows=sum(map(len,all_schedule.values())),new_remote_calls=0,new_cost_cny=0,
            protocol_sha256=binding,predictions_sha256=sha(OUT/"PREDICTIONS.json")))
    else:
        for k,v in artifacts.items():
            save(OUT/k,v)
        save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json",*artifacts)})


def grade():
    rows,_=verify()
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    rec=load(OUT/"PREDICTIONS.json");prev=load(s.predecessor.OUT/"PREDICTIONS.json")
    results={};official=trial.nom.fixed.official_parser()
    for design,items in rec.items():
        order=[dict(r,phase=v["phase"]) for r,v in zip(rows,items,strict=True)]
        for r,v in zip(items,prev,strict=True):
            assert r["case"]==v["case"]
            r["arms"]["frozen76"]=dict(decision=v["arms"]["frozen76"]["decision"])
        dest=OUT/("official_"+design);dest.mkdir(exist_ok=True)
        data,_,_,pin,summary=official.benchmark(dest,order,items,list(items[0]["arms"]),"paid_final","frozen76")
        results[design]=dict(summary=summary,per_case=list(data.values()))
        print(design,{k:v["joint"] for k,v in summary["all"]["arms"].items()},flush=True)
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
