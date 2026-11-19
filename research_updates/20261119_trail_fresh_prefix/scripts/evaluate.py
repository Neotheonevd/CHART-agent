"""Score sealed native predictions using the original GAIA label files, retaining all cases."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import front
from indexed_portable import averages,digest,measurement,read,save,sha
from location_protocol import mapped_pairs
from verify_study import decode


COMPARISONS={"both_peer":("both","peer"),"both_anchor":("both","anchor"),"matched_peer":("matched","peer"),
    "both_schema_peer":("both","schema_peer"),"schema_peer_peer":("schema_peer","peer"),
    "own_frozen":("own","frozen"),"own_both":("own","both"),"peer_floor":("peer","floor"),
    "both_floor":("both","floor"),"withdrawal_decoder":("both","both_dropcheck_off"),
    "accusation_decoder":("both","both_addcheck_off"),"joint_decoder":("both","both_joint_off")}


def label_at(root,c,manifest):
    ref=manifest["labels"][c]
    path=root/(c+".json")
    if not path.exists():
        path=root/(ref["reference_case"]+".json")
    data=path.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==ref["blob"]
    patch=manifest["syntax_repair"]
    if ref["reference_case"]==patch["case"]:
        pos=patch["deleted_byte_index"]
        assert hashlib.sha256(data).hexdigest()==patch["original_sha256"] and data[pos:pos+1]==b","
        data=data[:pos]+data[pos+1:]
        assert hashlib.sha256(data).hexdigest()==patch["effective_sha256"]
    value=json.loads(data)
    def normal(name):
        lower=name.lower().strip().replace(" ","")
        cats=manifest["categories"]
        exact=next((x for x in cats if x.lower().replace(" ","")==lower),None)
        return exact or next((x for x in cats if lower and lower in x.lower().replace(" ","")),name.lower().strip())
    return value,{(e["location"],normal(e["category"])) for e in value["errors"]}


def interval(rows):
    if not any(a or b for a,b in rows):
        return {"joint":[0,0],"precision":[0,0]}
    rng=random.Random(20261119)
    n=len(rows)
    joint=[]; precision=[]
    for _ in range(10000):
        js=ps=0
        for a,b in rng.choices(rows,k=n):
            js+=a;ps+=b
        joint.append(js/n);precision.append(ps/n)
    def bounds(values):
        values.sort()
        def quantile(q):
            x=(len(values)-1)*q
            low=math.floor(x);return values[low]+(x-low)*(values[math.ceil(x)]-values[low])
        return [quantile(.025),quantile(.975)]
    return {"joint":bounds(joint),"precision":bounds(precision)}


def mechanism(coordinates,pred,meters,previous_winners):
    by_draw={}
    for d,cohort in coordinates.items():
        totals={}
        coverage=Counter(); budgets={};old_cases={}
        for c,record in cohort.items():
            details=record["details"]
            for name,info in details.items():
                u=budgets.setdefault(name,Counter())
                u["logical_calls"]+=len(info["calls"])
                for h in info["calls"]:
                    m=meters[d][c][h]
                    u["logical_tokens"]+=m["tokens"];u["unresolved_reserved_tokens"]+=m["liability"]
                u["complete_seven"]+=int(len(info["calls"])==7 and all(meters[d][c][h]["status"]=="COMPLETE" for h in info["calls"]))
                u["retained_floor"]+=int(pred[d][c][name]==pred[d][c]["floor"])
                for a in info.get("actions",[]):
                    u[a["op"]]+=1
                    u["joint_actions"]+=int(a["relation"]=="joint")
            for pair,(a,b) in {"own_frozen":("own","frozen"),"own_both":("own","both"),
                                "schema_native":("schema_peer","peer")}.items():
                l,r=details[a],details[b]
                stat=totals.setdefault(pair,Counter())
                if "reads" not in l or "reads" not in r:
                    stat["unavailable"]+=1;continue
                stat["compared"]+=1
                left=[tuple(x[:3]) for x in l["reads"]];right=[tuple(x[:3]) for x in r["reads"]]
                stat["read_order_or_set_changed"]+=int(left!=right)
                stat["read_set_changed"]+=int(set(left)!=set(right))
                stat["final_request_changed"]+=int(l["calls"][-1]!=r["calls"][-1])
                stat["inventory_changed"]+=int(pred[d][c][a]!=pred[d][c][b])
                stat["change_in_unique_windows"]+=len(set(left)^set(right))
            for branch,agenda in record["agendas"].items():
                prefix=branch+"_"
                coverage[prefix+"cases"]+=1
                coverage[prefix+"relation_edges"]+=len(agenda["edges"])
                coverage[prefix+"comparisons"]+=len(agenda["observables"])
                coverage[prefix+"comparisons_with_edge"]+=sum(rel is not None for _,rel,_ in agenda["observables"])
                peer=details["peer" if branch=="native" else "schema_peer"]
                coverage[prefix+"paired_reads"]+=sum(x is not None for x in peer["edits"]["required"])
            own=details["own"]
            feedback=own.get("feedback",[])
            coverage["own_accepted_new_read_credits"]+=sum(int(f["used_novel_source"]) for f in feedback)
            coverage["own_read_opportunities"]+=len(feedback)
            coverage["own_cases_with_credit"]+=int(any(f["used_novel_source"] for f in feedback))
            if c in previous_winners:
                old_cases[c]={name:pred[d][c][name] for name in ("both","peer")}
        by_draw[d]=dict(readers=totals,coverage=coverage,logical=budgets,revisited_winners=list(old_cases))
    return by_draw


def evaluate(release,traces,labels):
    p=front.protocol(release)
    assert all(sha(release/k)==h for k,h in read(release/"FROZEN.json").items())
    inputs=read(release/"SCORING_INPUTS.json")
    pred=read(release/"PREDICTIONS.json")
    meters=read(release/"RECEIPTS_HASHED.json")
    coords=decode(read(release/"EVIDENCE_COORDINATES.json"))
    cases={};samples={}; sets={}; categories=inputs["categories"]
    rows={r["case"]:r for r in p["cases"]}; draws=p["draws"]
    modes=list(next(iter(pred[draws[0]].values())))
    previous_winners=("c60ad8608dd94271a6c6805eedfa26a8","3acaa3150977e199eddb95c64f2ada2e")
    for c,row in rows.items():
        events=front.events_for(traces,row)
        _,gold=label_at(labels,c,inputs)
        names={e["span_id"]:i for i,e in enumerate(events)}
        geom={"kinds":[e["structure"]["kind"] for e in events],"nodes":[[names.get(e["structure"]["parent"]),[]] for e in events]}
        cases[c]={"gold_pairs":sorted(gold),"by_view":{}}
        for view in ("native","mapped"):
            rec=cases[c]["by_view"][view]={}
            for d in draws:
                rec[d]={}
                for name in modes:
                    actual=pred[d][c][name]
                    found=set(map(tuple,actual if view=="native" else mapped_pairs(actual,geom,events)[0]))
                    measured=measurement(gold,found)
                    samples[view,d,c,name]=measured; sets[view,d,c,name]=found
                    rec[d][name]=dict(joint=measured[0],precision=measured[1],location=measured[2],
                        tp=len(gold&found),fp=len(found-gold),fn=len(gold-found))
    folds={"all":list(rows),**p["folds"],"official_unpatched_116":[c for c,r in rows.items() if r["reference_case"]!=inputs["syntax_repair"]["case"]]}
    views={}
    for view in ("native","mapped"):
        views[view]={}
        for d in draws:
            views[view][d]={}
            for fold,cohort in folds.items():
                methods,contrasts={},{}
                for name in modes:
                    values=[cases[c]["by_view"][view][d][name] for c in cohort]
                    avg=averages([samples[view,d,c,name] for c in cohort],categories)
                    methods[name]=dict(joint=avg["location_category_joint"],precision=avg["pair_precision"],
                        location=avg["location_accuracy"],category_f1=avg["weighted_category_f1"],
                        **{k:sum(r[k] for r in values) for k in ("tp","fp","fn")})
                for key,(left,right) in COMPARISONS.items():
                    counts=Counter();wins=[];losses=[]
                    for c in cohort:
                        vals=cases[c]["by_view"][view][d]
                        diff=vals[left]["joint"]-vals[right]["joint"]
                        if diff>0:wins.append(c)
                        if diff<0:losses.append(c)
                        truth=set(map(tuple,cases[c]["gold_pairs"]))
                        a=sets[view,d,c,left];b=sets[view,d,c,right]
                        counts.update(gained_true=len((a-b)&truth),lost_true=len((b-a)&truth),
                                      new_false=len((a-b)-truth),cleared_false=len((b-a)-truth))
                    contrasts[key]=dict(joint=methods[left]["joint"]-methods[right]["joint"],
                        precision=methods[left]["precision"]-methods[right]["precision"],wins=wins,losses=losses,**counts)
                views[view][d][fold]=dict(n=len(cohort),methods=methods,comparisons=contrasts)
    paired={}
    for fold in ("all","confirm"):
        paired[fold]={}
        for key in ("both_peer","both_anchor","matched_peer","both_schema_peer","own_frozen"):
            a,b=COMPARISONS[key]
            diffs=[]
            for c in folds[fold]:
                native=cases[c]["by_view"]["native"]
                diffs.append(tuple(mean(native[d][a][k]-native[d][b][k] for d in draws) for k in ("joint","precision")))
            paired[fold][key]=dict(joint=mean(x[0] for x in diffs),precision=mean(x[1] for x in diffs),
                                     paired_by_trace_95=interval(diffs))
    checks=[]
    for d in draws:
        for fold in ("all","confirm"):
            for ref in ("both_peer","both_anchor"):
                contrast=views["native"][d][fold]["comparisons"][ref]
                checks.append(dict(draw=d,fold=fold,comparison=ref,passed=contrast["joint"]>0 and contrast["precision"]>=0))
    report=dict(views=views,paired_draws=paired,promotion=dict(passed=all(c["passed"] for c in checks),checks=checks),
                mechanism=mechanism(coords,pred,meters,previous_winners),across_draws={m:sum(pred[draws[0]][c][m]==pred[draws[1]][c][m] for c in rows) for m in modes},
                previous_winners={d:{c:{m:cases[c]["by_view"]["native"][d][m] for m in ("both","peer")} for c in previous_winners} for d in draws},
                actual_cny=None)
    return cases,report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,default=HERE.parent)
    cli.add_argument("--traces",type=Path,required=True);cli.add_argument("--labels",type=Path,required=True)
    args=cli.parse_args()
    cases,report=evaluate(args.release,args.traces,args.labels)
    save(args.release/"CASES.json",cases);save(args.release/"SCORES.json",report)
    print(json.dumps(report["promotion"]),flush=True)
