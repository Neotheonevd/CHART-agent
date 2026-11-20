"""Grade sealed predictions and follow individual additions/removals across paired conditions."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial
from trial import read,save,sha,digest

CONTRASTS=[("bound",n) for n in ("peer","learned_legacy","canonical","literal_only","hand_bound","hand_legacy",*trial.ABLATIONS)]
CONTRASTS += [("canonical","learned_legacy"),("literal_only","canonical"),("hand_bound","hand_legacy"),("learned_legacy","hand_legacy")]


def score(args):
    protocol,base,tax,_=trial.setup(args.kit,args.parent,args.reader)
    from evaluate import label_at,interval
    from indexed_portable import averages,measurement
    from location_protocol import mapped_pairs
    from score_choices import geometry
    kit=args.kit
    assert all(sha(kit/n)==h for n,h in read(kit/"FROZEN.json").items())
    manifest=read(args.parent/"SCORING_INPUTS.json");pred=read(kit/"PREDICTIONS.json")
    evidence=trial.previous.previous.decode(read(kit/"EVIDENCE.json"));meters=read(kit/"RECEIPTS.json")
    folds={"all":protocol["cases"],**protocol["folds"],"outside_design_101":[c for c in protocol["cases"] if c not in protocol["folds"]["design"]],
           "official_unpatched_116":[r["case"] for r in base["cases"] if r["reference_case"]!=manifest["syntax_repair"]["case"]]}
    rows={};measured={};diffs={};edits={d:{} for d in protocol["draws"]};gauges={};tallies=defaultdict(Counter)
    for row in base["cases"]:
        c=row["case"];ev=trial.front.events_for(args.traces,row);geom=geometry(ev)
        _,gold=label_at(args.labels,c,manifest)
        rows[c]={"gold":sorted(gold),"views":{}}
        for draw in protocol["draws"]:
            rec=evidence[draw][c];by_arm=pred[draw][c];assert set(by_arm)==trial.NAMES
            entry={}
            for arm,info in rec["details"].items():
                g=gauges.setdefault(draw,{}).setdefault(arm,Counter())
                receipts=[meters[draw][c][h] for h in info["calls"]]
                g["calls"]+=len(receipts);g["tokens"]+=sum(r["tokens"] for r in receipts)
                g["prompt_tokens"]+=sum(r.get("prompt",0) for r in receipts);g["output_tokens"]+=sum(r.get("completion",0) for r in receipts)
                g["valid_full"]+=int(len(receipts)==7 and all(r["status"]=="COMPLETE" and r.get("valid") for r in receipts))
                if arm in ("peer","schema_peer"):
                    rd=info.get("edits",{}).get("reads",[])
                    g["reads"]+=len(rd);g["original_characters"]+=sum(b-a for _,a,b,*_ in rd)
                    continue
                g["reads"]+=info.get("lookups",0);g["original_characters"]+=info.get("characters",0)
                for name,mechanism in info.get("mechanism",{}).items():
                    g2=tallies[draw,name];g2.update(mechanism["counts"])
                    actions=[]
                    for edit in mechanism["edits"]:
                        local={k:v for k,v in edit.items() if k not in ("add","drop")}
                        for op in ("add","drop"):
                            local[op]=[]
                            for sid,cat in edit[op]:
                                hit=(sid,cat) in gold
                                g2[op+("_true" if hit else "_false")]+=1
                                local[op].append([sid,cat,hit])
                        actions.append(local)
                    if actions:
                        entry[name]=actions
            if entry:
                edits[draw][c]=entry
            for view in ("native","mapped"):
                table=rows[c]["views"].setdefault(view,{})[draw]={}
                points={}
                for name,pairs in by_arm.items():
                    points[name]=found=set(map(tuple,pairs if view=="native" else mapped_pairs(pairs,geom,ev)[0]))
                    m=measured[c,view,draw,name]=measurement(gold,found)
                    table[name]=dict(joint=m[0],precision=m[1],location=m[2],tp=len(found&gold),fp=len(found-gold),fn=len(gold-found))
                for a,b in CONTRASTS:
                    added,dropped=points[a]-points[b],points[b]-points[a]
                    diffs[c,view,draw,a,b]={"gain_correct":len(added&gold),"gain_false":len(added-gold),
                        "drop_correct":len(dropped&gold),"drop_false":len(dropped-gold),"changed":int(points[a]!=points[b])}
    tables={};comparisons={};paired={}
    for view in ("native","mapped"):
        for fn,cohort in folds.items():
            by_draw=tables.setdefault(view,{})[fn]={}
            for draw in protocol["draws"]:
                summary=by_draw[draw]={}
                for name in sorted(trial.NAMES):
                    values=averages([measured[c,view,draw,name] for c in cohort],tax["categories"])
                    counts={k:sum(rows[c]["views"][view][draw][name][k] for c in cohort) for k in ("tp","fp","fn")}
                    summary[name]={**values,**counts}
                contrasts=comparisons.setdefault(view,{}).setdefault(fn,{})[draw]={}
                for a,b in CONTRASTS:
                    counts=Counter();wins=[];losses=[]
                    for c in cohort:
                        counts.update(diffs[c,view,draw,a,b]);delta=measured[c,view,draw,a][0]-measured[c,view,draw,b][0]
                        if delta>0:wins.append(c)
                        if delta<0:losses.append(c)
                    contrasts[a+"_vs_"+b]=dict(joint=summary[a]["location_category_joint"]-summary[b]["location_category_joint"],
                        precision=summary[a]["pair_precision"]-summary[b]["pair_precision"],wins=wins,losses=losses,**counts)
            if fn not in ("all","confirm"):
                continue
            combined=paired.setdefault(view,{})[fn]={}
            for a,b in CONTRASTS:
                delta=[tuple(sum(measured[c,view,d,a][k]-measured[c,view,d,b][k] for d in protocol["draws"])/len(protocol["draws"])
                             for k in (0,1)) for c in cohort]
                combined[a+"_vs_"+b]=dict(joint=sum(d[0] for d in delta)/len(delta),precision=sum(d[1] for d in delta)/len(delta),interval95=interval(delta))
    activity={d:{arm:dict(v) for (draw,arm),v in tallies.items() if draw==d} for d in protocol["draws"]}
    gates=[]
    for group in ("all","confirm"):
        for d in protocol["draws"]:
            difference=comparisons["native"][group][d]["bound_vs_learned_legacy"]
            gates.append(dict(name="joint_preserved_precision_increases",group=group,draw=d,
                              passed=difference["joint"]>=0 and difference["precision"]>0))
    gates.append(dict(name="pairwise_joint_above_peer_full117",passed=paired["native"]["all"]["bound_vs_peer"]["interval95"]["joint"][0]>0))
    transfer_count=sum(a["verdict"] in ("upstream_origin","downstream_change") for by_case in edits.values() for e in by_case.values() for a in e.get("bound",[]))
    gates.append(dict(name="an_executed_value_transfer",passed=transfer_count>0,count=transfer_count))
    summary=dict(tables=tables,comparisons=comparisons,across_draws=paired,usage=gauges,activity=activity,promotion=gates,
                 promote=all(g["passed"] for g in gates),input_sha256=sha(kit/"FROZEN.json"),scorer_manifest_sha256=sha(args.parent/"SCORING_INPUTS.json"))
    for name,obj in (("CASES.json",rows),("EDITS.json",edits),("SCORES.json",summary)):
        if args.write:save(kit/name,obj)
        assert digest(read(kit/name))==digest(obj)
    print("checked",len(rows),"traces",gates,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for n in ("parent","reader","traces","labels"):
        cli.add_argument("--"+n,required=True,type=Path)
    cli.add_argument("--write",action="store_true")
    score(cli.parse_args())
