"""Keep independently located TRAIL errors, then test whether early category agreement can restore a lost label."""
import argparse
import ast
import base64
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Dict,List


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"runs/trail_two_readings117_20261120_01"
FIRST=ROOT/"runs/trail_reader_choice117_20261119_01/release_download"
SECOND=ROOT/"runs/trail_value_use117_20261119_01/release_download"
SOURCE_PARENT=ROOT/"runs/trail_fresh_prefix117_20261119_01/release_download"
SCORER=ROOT.parent/"ceri-research/reports/upstream_protocol_sources/trail_calculate_scores.py"
LABELS=ROOT.parent/"ceri-research/runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
COMMITS=("c81470af2dd6b63dacd1b82bd30ed125728787be","2ef3cf9d46988f100af50a3c82b7e1dc8075c2b4")
NAMES=("peer_left","peer_right","union","intersection","corroborated","no_restore","no_filter","exact_only")


def read(path):
    return json.loads(path.read_bytes())


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def emit(path,value):
    raw=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==raw,path
    else:
        tmp=path.with_suffix(".pending")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return sha(raw)


def decode(value):
    assert value["codec"]=="gzip+base64"
    data=gzip.decompress(base64.b64decode(value["payload"]))
    assert sha(data)==value["sha256"] and len(data)==value["bytes"]
    return json.loads(data)


def families(a,b):
    def pairs(x,k):
        return set(map(tuple,x[k]))
    def locations(values):
        return {loc for loc,_ in values}
    fa,fb=pairs(a,"peer"),pairs(b,"peer")
    da,db=pairs(a,"draft"),pairs(b,"draft")
    ea,eb=pairs(a,"floor"),pairs(b,"floor")
    union=fa|fb
    repeated=locations(fa)&locations(fb)
    # Independent evidence is taken from the other draw at the identical span.
    retained={u for u in fa if u[0] in repeated or u in (eb|db)}
    retained.update(u for u in fb if u[0] in repeated or u in (ea|da))
    restore={u for u in (ea&eb)&(da|db) if u[0] in repeated}
    exact=(fa&fb)|(fa&(eb|db))|(fb&(ea|da))
    variants=dict(peer_left=fa,peer_right=fb,union=union,intersection=fa&fb,
                  corroborated=retained|restore,no_restore=retained,no_filter=union|restore,
                  exact_only=exact|restore)
    return {k:[list(pair) for pair in sorted(v)] for k,v in variants.items()}


def generate(first,second,out):
    preds,provenance,history,all_ids={}, {},{}, set()
    folds=None
    for key,kit,draws,commit in zip(("IJ","MN"),(first,second),(("I","J"),("M","N")),COMMITS,strict=True):
        # Only upstream coordinates, model receipts, and registered cohorts are opened here.
        pins={f:sha((kit/f).read_bytes()) for f in ("PREDICTIONS.json","RECEIPTS.json","EVIDENCE.json","PROTOCOL.json")}
        coords,meters=read(kit/"PREDICTIONS.json"),read(kit/"RECEIPTS.json")
        evidence=decode(read(kit/"EVIDENCE.json"))
        protocol=read(kit/"PROTOCOL.json")
        if folds is None:
            folds=protocol["folds"]
        assert folds==protocol["folds"] and len(protocol["cases"])==117
        a,b=draws
        assert set(coords[a])==set(coords[b])==set(protocol["cases"])
        preds[key]={c:families(coords[a][c],coords[b][c]) for c in protocol["cases"]}
        usage=Counter()
        by_case={}
        for c in protocol["cases"]:
            rows=[]
            for d in draws:
                keys=evidence[d][c]["details"]["peer"]["calls"]
                calls=[meters[d][c][h] for h in keys]
                assert len(set(keys))==len(keys)<=7
                debit=sum(m["tokens"]+m.get("liability",0) for m in calls)
                assert debit<=360000
                for m in calls:
                    usage[m["status"]]+=1
                    if m["status"]=="COMPLETE":
                        assert m["id_hash"] not in all_ids and m["model"]=="deepseek-flash"
                        all_ids.add(m["id_hash"])
                        usage["tokens"]+=m["tokens"]
                rows.append(dict(draw=d,requests=keys,logical_calls=len(keys),debit=debit))
            by_case[c]=rows
        provenance[key]=dict(commit=commit,files=pins,usage=dict(usage))
        history[key]=by_case
    spec=dict(source=provenance,folds=folds,benchmark="TRAIL-GAIA official native span IDs, 117 historical development traces",
        method="Use only two frozen collaborator trajectories per trace. Retain a final pair at a location named in both finals. Retain one-sided locations only with an exact pair in the other draw's earlier draft or pre-verdict candidate floor. Restore pairs present in both floors and at least one draft when both final verdicts name the location. No external model, label feedback, or third draw.",
        comparisons="Same exact source calls in the union, intersection and each candidate. Removing restoration, removing the one-sided filter, and requiring exact support in place of location agreement are separate ablations. A single run uses up to seven requests and serves only as a per-draw reference. No additional paid API calls in this study.",
        claim="Promote only if native joint is at least equal to the equal-budget union and paired precision strictly higher for both full 117 and prespecified confirm 77 in each of the disjoint draw pairs. The pooled 95% trace-bootstrap lower bound for equal-budget precision must exceed zero. Otherwise retain the candidate only for diagnosis. Report decompositions of missed official pairs by location coverage and erroneous categories. Inputs and policies had prior development exposure.",
        code=sha(Path(__file__).read_bytes()))
    digest=emit(out/"CANDIDATES.json",preds)
    used=emit(out/"USED_SLOTS.json",history)
    reg=emit(out/"PROTOCOL.json",spec)
    emit(out/"FROZEN.json",dict(protocol=reg,predictions=digest,used_slots=used))
    print("Sealed",len(all_ids),"historical responses, zero new calls;",digest)


def official_scorer(path,expected):
    import numpy as np
    raw=path.read_bytes().replace(b"\r\n",b"\n")
    blob=lambda b:hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
    raw=next(r for r in (raw,raw.rstrip(b"\n")+b"\n") if blob(r)==expected)
    methods=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in ("normalize_category","calculate_metrics")]
    assert len(methods)==2
    context=dict(np=np,Dict=Dict,List=List)
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),"exec"),context)
    return context["calculate_metrics"]


def interval(values):
    rng=random.Random(20261120)
    n=len(values)
    res=sorted(100*sum(rng.choices(values,k=n))/n for _ in range(4000))
    return [round(res[math.floor(.025*(len(res)-1))],4),round(res[math.ceil(.975*(len(res)-1))],4)]


def grade(parent,labels,scorer,out):
    frozen=read(out/"FROZEN.json")
    assert (out/"GITHUB_protocol.json").is_file()
    assert all(sha((out/(name+".json")).read_bytes())==frozen[k] for k,name in
               (("protocol","PROTOCOL"),("predictions","CANDIDATES"),("used_slots","USED_SLOTS")))
    protocol=read(out/"PROTOCOL.json")
    assert sha(Path(__file__).read_bytes())==protocol["code"]
    pred=read(out/"CANDIDATES.json")
    sys.path.insert(0,str(parent/"scripts"))
    from evaluate import label_at
    source=read(parent/"SCORING_INPUTS.json")
    official=official_scorer(scorer,source["official_scorer_blob"])
    all_cases=list(pred["IJ"])
    counts={}
    for c in all_cases:
        data,truth=label_at(labels,c,source)
        record={}
        for pair,rows in pred.items():
            arms={}
            for n,values in rows[c].items():
                guesses=set(map(tuple,values))
                scored=official(data,{"errors":[dict(location=x,category=k) for x,k in values]},source["categories"])
                tp=len(guesses&truth);fp=len(guesses-truth)
                joint=tp/len(truth) if truth else 0
                assert math.isclose(scored["joint_accuracy"],joint,abs_tol=1.e-12)
                arms[n]=dict(joint=joint,precision=tp/len(guesses) if guesses else 0.,
                    location=scored["location_accuracy"],tp=tp,fp=fp,fn=len(truth)-tp)
            combined=set(map(tuple,rows[c]["union"]))
            span={a for a,_ in combined}
            missed=truth-combined
            candidate=set(map(tuple,rows[c]["corroborated"]))
            parts=dict(gold=len(truth),pair_in_either=len(truth&combined),miss_at_seen_location=sum(a in span for a,_ in missed),
                miss_at_unseen_location=sum(a not in span for a,_ in missed),
                added_true=len((candidate-combined)&truth),added_false=len((candidate-combined)-truth),
                removed_true=len((combined-candidate)&truth),removed_false=len((combined-candidate)-truth))
            assert sum(parts[k] for k in ("pair_in_either","miss_at_seen_location","miss_at_unseen_location"))==len(truth)
            record[pair]=dict(arms=arms,coverage=parts)
        counts[c]=record
    groups=dict(all=all_cases,**protocol["folds"])
    aggregate={}
    for g,ids in groups.items():
        results={}
        for pair in pred:
            table={}
            for n in NAMES:
                values=[counts[c][pair]["arms"][n] for c in ids]
                table[n]={measure:round(100*sum(v[measure] for v in values)/len(ids),5) for measure in ("joint","precision","location")}
                table[n].update({k:sum(v[k] for v in values) for k in ("tp","fp","fn")})
            cover=Counter()
            for c in ids:
                cover.update(counts[c][pair]["coverage"])
            results[pair]=dict(table=table,coverage=dict(cover))
        intervals={}
        for m in ("precision","joint"):
            delta=[sum(counts[c][pair]["arms"]["corroborated"][m]-
                       counts[c][pair]["arms"]["union"][m] for pair in pred)/len(pred) for c in ids]
            intervals[m]=dict(mean_pp=round(100*sum(delta)/len(ids),4),ci95_pp=interval(delta))
        aggregate[g]=dict(n=len(ids),pairs=results,paired=intervals)
    achieved=all(aggregate[g]["pairs"][k]["table"]["corroborated"]["joint"]>=aggregate[g]["pairs"][k]["table"]["union"]["joint"]
                 and aggregate[g]["pairs"][k]["table"]["corroborated"]["precision"]>aggregate[g]["pairs"][k]["table"]["union"]["precision"]
                 for k in pred for g in ("all","confirm")) and aggregate["all"]["paired"]["precision"]["ci95_pp"][0]>0
    emit(out/"CASES.json",counts)
    emit(out/"SCORES.json",dict(groups=aggregate,promote=achieved,official_blob=source["official_scorer_blob"]))
    print(json.dumps(dict(fit=achieved,pooled=aggregate["all"]["paired"],tables={
        k:{v:tab["table"][v] for v in ("union","corroborated","intersection")} for k,tab in aggregate["all"]["pairs"].items()})))


if __name__=="__main__":
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("stage",choices=("generate","grade"))
    for name,default in (("first",FIRST),("second",SECOND),("parent",SOURCE_PARENT),("labels",LABELS),("scorer",SCORER),("out",OUT)):
        pa.add_argument("--"+name,type=Path,default=default)
    args=pa.parse_args()
    if args.stage=="generate":
        generate(args.first,args.second,args.out)
    else:
        grade(args.parent,args.labels,args.scorer,args.out)
