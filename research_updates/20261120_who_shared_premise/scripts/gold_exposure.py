"""Post-score audit of original source exposure and correct new nominations."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import premise_run as run
from premise_run import OUT,p,s


def compute():
    assert (OUT/"GITHUB_sealed.json").is_file() and (OUT/"SCORES.json").is_file()
    pred=s.read(OUT/"PREDICTIONS.json")
    assert run.hash_file(OUT/"PREDICTIONS.json")==s.read(OUT/"FROZEN.json")["predictions"]
    score=s.read(OUT/"JOINT_BY_CASE.json")
    labels=s.read(s.KIT/"scoring/labels.json")
    pub=s.read(s.MASK/"inputs/public.json")
    cohort=s.read(s.MASK/"inputs/cohort.json")
    identity=run.initialize()
    result={}
    for d in run.DRAWS:
        counters={route:{g:Counter() for g in ("all","Hand-Crafted","Algorithm-Generated")} for route in p.ROUTES}
        cases={}
        for row,record in zip(cohort,pred[d],strict=True):
            c=row["case"]
            trace=run.source_trace(row,pub[c],identity)
            truth=labels[c]
            step=int(truth["mistake_step"])
            actor=truth["mistake_agent"]
            neither=not (score[d]["atap"][c] or score[d]["corex"][c])
            incomplete=any(x["status"]!="complete" for x in record["receipts"].values())
            cases[c]={}
            for route,arm in record["routes"].items():
                focus=[]
                for a,b in arm["sources"]["ranges"][:2]:
                    focus.extend(trace.slices(a,b))
                seen=sum(len(v["text"]) for v in focus if v["step"]==step)
                def matches(o):
                    dec=o["choice"]
                    return bool(o["revise"] and dec and dec["step"]==step and dec["agent"]==actor)
                proposed=any(matches(o) for o in arm["obs"])
                metrics=dict(scheduled=1,both_initial_wrong=int(neither),both_wrong_gold_visible=int(neither and seen>0),
                     both_wrong_gold_24=int(neither and seen>=24),
                     both_wrong_any_reader_proposed_gold=int(neither and proposed),
                     both_wrong_gold_adopted=int(neither and score[d][route+"_full"][c]),
                     no_unknown=int(not incomplete),
                     net_excluding_unknown=(score[d][route+"_full"][c]-score[d]["corex"][c]) if not incomplete else 0)
                for group in ("all",row["group"]):
                    counters[route][group].update(metrics)
                cases[c][route]=dict(focus_at_gold=seen,both_initial_wrong=bool(neither),
                      proposed_correct_as_revision=proposed,missing_any=incomplete)
        result[d]=dict(groups=counters,cases=cases)
    s.write(OUT/"SOURCE_COVERAGE.json",result)
    for d,rows in result.items():
        for r,groups in rows["groups"].items():
            print(d,r,dict(groups["all"]))


if __name__=="__main__":
    compute()
