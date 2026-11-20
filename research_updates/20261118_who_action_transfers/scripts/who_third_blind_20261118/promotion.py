"""Conditionally retest every improving dispatch rule on all existing disjoint task assignments."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import tempfile

import slot_trial as slot

trial,s,a=slot.trial,slot.s,slot.a
load,save,sha=s.load,s.save,s.sha
OUT=s.ROOT/"runs/who_blind_slot_confirmation184_20261118_01"


def prepare():
    slot.verify()
    if (slot.OUT/"SCORES.json").exists():
        raise ValueError("This conditional comparison must be frozen before inspecting the original result")
    OUT.mkdir(exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(source=sha(slot.OUT/"PROTOCOL.json"),code_sha256=sha(Path(__file__)),design=
        "After the original substitution study is scored, select every implementable condition which strictly increases full-184 official joint correct vs that study's reference on the original partition. Do not change the mechanism. Rerun each missing condition on all three existing original-question-disjoint partitions under the original call/token caps and audit from independent archive bytes. Already completed selected conditions reuse the hash-bound grouped predictions. Record whole and held-phase effects even if negative. No new examples or independent provider draws are implied."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def complete():
    rows,caps=slot.verify()
    p=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code_sha256"]==sha(Path(__file__)) and p["source"]==sha(slot.OUT/"PROTOCOL.json")
    assert load(slot.OUT/"DONE.json")["score_sha256"]==sha(slot.OUT/"SCORES.json")
    scored=load(slot.OUT/"SCORES.json")["designs"]
    orig=scored["original"]["summary"]["all"]["arms"]
    chosen=[k for k in slot.method.CONDITIONS if orig[k]["joint"]>orig["reference83"]["joint"]]
    extra=[k for k in chosen if k not in scored["closest"]["summary"]["all"]["arms"]]
    extra_scores={}
    if extra:
        pubs={r["case"]:s.public_case(r) for r in rows}
        parts=load(slot.cohort.COST_REF/"PARTITIONS.json")
        prior=load(slot.OUT/"PREDICTIONS.json")
        earlier=load(s.predecessor.OUT/"PREDICTIONS.json")
        template={}
        binding=sha(OUT/"PROTOCOL.json")
        def simulate(archive,audit):
            with tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
                bank=trial.wire.PhysicalBytes(archive) if audit else archive
                records,schedules={},{}
                with (trial.wire.file_boundary() if audit else nullcontext()):
                    for design in slot.PARTS[1:]:
                        order=[dict(r,phase=parts[design][r["case"]]) for r in rows]
                        cells={r["case"]:dict(case=r["case"],phase=r["phase"],group=r["group"],arms={}) for r in order}
                        schedules[design]={}
                        for name in extra:
                            got,plan=slot.method.execute(name,order,pubs,lambda _:bank,Path(tmp)/design/name,caps,binding)
                            schedules[design][name]=plan
                            for case,v in got.items():
                                cells[case]["arms"][name]=v
                        records[design]=list(cells.values())
                        print("audited" if audit else "ran",design,extra,flush=True)
                return records,schedules
        with s.offline():
            src=a.parent.parent.ProposalSources()
            records,schedules=simulate(src,False)
            save(OUT/"PREDICTIONS.json",records);save(OUT/"SCHEDULES.json",schedules)
            save(OUT/"PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in ("PROTOCOL.json","PREDICTIONS.json","SCHEDULES.json")})
            again,again_schedule=simulate(src,True)
            assert again==records and again_schedule==schedules
        official=trial.nom.fixed.official_parser()
        for design,items in records.items():
            order=[dict(r,phase=v["phase"]) for r,v in zip(rows,items,strict=True)]
            for r,b,f in zip(items,prior[design],earlier,strict=True):
                assert r["case"]==b["case"]==f["case"]
                r["base"]=b["base"]
                r["arms"]["reference83"]=dict(decision=b["base"])
                r["arms"]["frozen76"]=dict(decision=f["arms"]["frozen76"]["decision"])
            folder=OUT/("official_"+design);folder.mkdir(exist_ok=True)
            data,_,_,pin,summary=official.benchmark(folder,order,items,list(items[0]["arms"]),extra[0],"frozen76")
            template[design]=dict(summary=summary,per_case=list(data.values()))
        save(OUT/"EXTRA_SCORES.json",dict(designs=template,official_scorer_sha256=pin,predictions_sha256=sha(OUT/"PREDICTIONS.json")))
        extra_scores=template
    result={}
    for name in chosen:
        row={}
        for design in slot.PARTS:
            scores=extra_scores[design] if name in extra and design!="original" else scored[design]
            ref=scored[design]["summary"]
            row[design]={phase:{"native":ref[phase]["arms"]["reference83"]["joint"],
                        "candidate":scores["summary"][phase]["arms"][name]["joint"]} for phase in ("all","evaluation")}
        result[name]=row
    save(OUT/"RESULT.json",dict(passed=True,selected=chosen,new_grouped_workflows=len(extra)*3,comparison=result,
        protocol_sha256=sha(OUT/"PROTOCOL.json"),original_score_sha256=sha(slot.OUT/"SCORES.json"),
        extra_sha256=sha(OUT/"EXTRA_SCORES.json") if extra else None, new_remote_calls=0,new_cost_cny=0))
    print("above native on original partition:",chosen,result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","complete"))
    {"prepare":prepare,"complete":complete}[parser.parse_args().stage]()
