"""Post-seal official scoring and verification of public coordinates against the original source."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import premise_run as study
from premise_run import p, s, OUT, MATCHED, DRAWS


def within(lo,hi,ranges):
    return any(a<=lo and hi<=b for a,b in ranges)


def verify_evidence(outputs,rows,publics):
    identity=study.initialize()
    counts=Counter()
    ids=set()
    for draw in DRAWS:
        training=[out for out in outputs[draw] if out["phase"]=="calibration"]
        learned=p.fit(training)
        assert s.read(OUT/"training"/(draw+".json"))==dict(policy=learned,inputs=p.digest(p.encoded(training)))
        for row,out in zip(rows,outputs[draw],strict=True):
            assert (out["case"],out["phase"],out["group"],out["draw"])==(row["case"],row["phase"],row["group"],draw)
            trace=study.source_trace(row,publics[row["case"]],identity)
            wrapped={k:dict(decision=v) for k,v in out["seeds"].items()}
            assert out["stratum"]==p.stratum(wrapped)
            first=learned["routes"][out["stratum"]] if row["phase"]=="evaluation" else p.hand_route(out["stratum"])
            assert out["first"]==first and out["selected"]==out["routes"][first]["decisions"]["full"]
            assert set(out["receipts"])=={"corex","atap","plan",*(r+"_"+j for r in p.ROUTES for j in ("read","verify"))}
            for c in out["receipts"].values():
                counts[c["status"]]+=1
                if c["status"]=="complete":
                    assert c["id_hash"] not in ids and c["debit"]==c["usage"]["total_tokens"]<=c["reserve"]
                    ids.add(c["id_hash"])
                    for k in ("total_tokens","prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens"):
                        counts[k]+=c["usage"].get(k,0)
                else:
                    assert (c["status"]=="cap" and c["debit"]==0) or (c["status"]=="unknown" and c["debit"]==c["reserve"])
                    counts["unknown_liability_tokens"]+=c["debit"]
            for route,arm in out["routes"].items():
                meter=arm["sources"]
                a,b,t=meter["ranges"]
                assert 0<=a[0]<=a[1]<=b[0]<=b[1]<=t[0]<=t[1]==trace.size
                assert t[1]-t[0]==meter["endpoint_chars"]==min(p.TERMINAL_LIMIT,trace.size//4)
                assert a[1]-a[0]==b[1]-b[0]==min(p.SOURCE_LIMIT,t[0]//2)
                assert meter["focus_chars"]==2*(b[1]-b[0])
                pieces=dict(focus=trace.slices(*a)+trace.slices(*b),endpoint=trace.slices(*t))
                assert arm["slices"]==p.digest(p.encoded(pieces))
                for o in arm["obs"]:
                    for k in ("check","cause","outcome"):
                        ref=o[k]
                        if ref:
                            step,start,n,digest=ref
                            base=trace.offsets[step]+start
                            assert within(base,base+n,[t] if k=="outcome" else [a,b])
                            assert p.digest(trace.texts[step][start:start+n].encode())==digest
                            counts["verified_"+k]+=1
                    check,cause,endpoint=o["check"],o["cause"],o["outcome"]
                    assert o["source_ok"]==bool(o["choice"] and check and cause and cause[0]==o["choice"]["step"]
                                                and check[0] in arm["target_steps"])
                    assert o["ordered"]==bool(cause and endpoint and (cause[0]<endpoint[0] or
                        cause[0]==endpoint[0] and cause[1]+cause[2]<=endpoint[1]))
                    if o["choice"]:
                        assert o["choice"]["agent"]==trace.actors[o["choice"]["step"]]
                assert arm["decisions"]=={v:p.decide(arm["obs"],wrapped,arm["valid"],v) for v in p.VARIANTS}
                total=sum(out["receipts"][k]["debit"] for k in ("corex","atap","plan",route+"_read",route+"_verify"))
                assert total==arm["logical_debit"]<=study.CAP
    return dict(counts)


def decisions(o):
    variants={r+"_"+v:arm["decisions"][v] for r,arm in o["routes"].items() for v in p.VARIANTS}
    return dict(variants, **o["seeds"],learned=o["selected"], hand=o["routes"][p.hand_route(o["stratum"])]["decisions"]["full"])


def run():
    study.verify_registration()
    pre=s.read(OUT/"GITHUB_sealed.json")
    assert any(k.endswith("/FROZEN.json") for k in pre["checked_blobs"])
    frozen=s.read(OUT/"FROZEN.json")
    assert frozen["predictions"]==study.hash_file(OUT/"PREDICTIONS.json")
    assert frozen==s.read(OUT/"REPLAY_CHECK.json")
    outputs=s.read(OUT/"PREDICTIONS.json")
    rows=s.read(s.MASK/"inputs/cohort.json")
    counts=verify_evidence(outputs,rows,s.read(s.MASK/"inputs/public.json"))
    sys.path[:0]=[str(s.KIT),str(MATCHED/"scripts/support")]
    from grading import grade_decisions
    from paired_basis import family_interval
    labels=s.read(s.KIT/"scoring/labels.json")
    families={}
    for row in rows:
        path=s.DATA/row["group"]/row["filename"]
        assert study.hash_file(path)==labels[row["case"]]["source_sha256"]
        families[row["case"]]=p.digest(("Who&When question_ID "+s.read(path)["question_ID"]).encode())
    assert len(set(families.values()))==139
    names=list(decisions(outputs["A"][0]))
    scores,joints={},{}
    with tempfile.TemporaryDirectory() as tmp:
        for draw in DRAWS:
            scores[draw],joints[draw]={},{}
            for name in names:
                choices={o["case"]:decisions(o)[name] for o in outputs[draw]}
                target=Path(tmp)/draw/name
                s.write(target/"predictions.json",[dict(case=k,decision=v) for k,v in choices.items()])
                result=grade_decisions(s.KIT,target,rows,choices)
                scores[draw][name]=result["groups"]
                joints[draw][name]={k:int(v["official_text"]["joint"]) for k,v in result["by_case"].items()}
    groups={"all":[r["case"] for r in rows],"evaluation":[r["case"] for r in rows if r["phase"]=="evaluation"],
            "hand":[r["case"] for r in rows if r["group"]=="Hand-Crafted"],
            "evaluation_hand":[r["case"] for r in rows if r["group"]=="Hand-Crafted" and r["phase"]=="evaluation"]}
    def contrast(candidate,base,group):
        ids=groups[group]
        deltas={c:0 for c in ids}
        trials={}
        for d in DRAWS:
            changes={c:joints[d][candidate][c]-joints[d][base][c] for c in ids}
            trials[d]=dict(wins=[c for c in ids if changes[c]==1],losses=[c for c in ids if changes[c]==-1],
                           net=sum(changes.values()))
            for c,v in changes.items():
                deltas[c]+=v
        return dict(draws=trials,n_per_draw=len(ids),mean_delta_pp=round(50*sum(deltas.values())/len(ids),4),
                    family_95_pp=family_interval(deltas,families,2))
    comparisons={}
    for x,y in (("learned","fixed_full"),("learned","hand"),("learned","corex"),
                ("shared_full","between_full"),("shared_full","fixed_full"),("shared_full","corex")):
        comparisons[x+"__"+y]={g:contrast(x,y,g) for g in groups}
    promoted=all(comparisons["learned__"+base]["evaluation"]["family_95_pp"][0]>0 and
                 all(v["net"]>0 for v in comparisons["learned__"+base]["evaluation"]["draws"].values())
                 for base in ("fixed_full","hand","corex"))
    promoted=promoted and comparisons["learned__corex"]["evaluation_hand"]["mean_delta_pp"]>0
    activity={}
    for d in DRAWS:
        draw={}
        for route in p.ROUTES:
            counters=Counter()
            for o in outputs[d]:
                arm=o["routes"][route]
                new=arm["decisions"]["full"]
                case=o["case"]
                counters["valid_plan"]+=arm["valid"]
                counters["changed"]+=new!=o["incumbent"]
                outside=bool(new and new not in o["seeds"].values())
                counters["out_of_pool"]+=outside
                counters["recovered_outside"]+=bool(outside and joints[d][route+"_full"][case])
                counters["lost_incumbent"]+=joints[d]["corex"][case] and not joints[d][route+"_full"][case]
                counters["both_witnessed"]+=all(p.accepted(v) for v in arm["obs"])
                counters["route_chosen_on_evaluation"]+=o["phase"]=="evaluation" and o["first"]==route
                counters["logical_token_debit"]+=arm["logical_debit"]
                for v in p.VARIANTS:
                    counters["decision_changes_without_"+v]+=new!=arm["decisions"][v]
            draw[route]=dict(counters)
        activity[d]=draw
    scores_out=dict(scores=scores,contrasts=comparisons,upgrade=bool(promoted),evidence=counts,
                    activity=activity,distinct_families=len(set(families.values())))
    s.write(OUT/"SCORES.json",scores_out)
    s.write(OUT/"JOINT_BY_CASE.json",joints)
    print(json.dumps(dict(trials={d:{name:scores[d][name]["all"]["official_text"]["joint"] for name in
                  ("corex","atap","shared_full","between_full","fixed_full","learned","hand")} for d in DRAWS},
                  evidence=counts,upgrade=bool(promoted)),indent=2))


if __name__=="__main__":
    run()
