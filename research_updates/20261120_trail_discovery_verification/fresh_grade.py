"""Independent native-metric evaluation of both freshly sampled complete TRAIL experiments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fresh_full as full
import grade_study as main
from run_study import io,p
from fresh_full import base,challenge
import grade_open as grading
import score_transfer as scoring


def official(sets):
    converted={"M":sets["O"],"N":sets["P"]}
    scores,groups,families=grading.trail_grades(converted)
    return {"O":scores["M"],"P":scores["N"]},groups,families


def audit_tail(c,d,case,trace,tax):
    if not case["eligible"]:
        assert not case["tail"]
        return 0,0
    rows=base.source.exposure(trace)
    floor=case["outputs"]["floor"]
    pos={e["identifier"]:i for i,e in enumerate(trace.events)}
    draft={f"D{i}":pair for i,pair in enumerate(floor)}
    basic=dict(categories=tax["categories"],definitions=tax["definitions"],sources=rows)
    def bind(i,s):
        return base.source.locate(dict(event=i,quote=s),trace,rows)
    anchor_count=0
    for stage,meter in case["tail"].items():
        box=full.OUT/"wire"/d/c/stage/"slot_00"
        if meter["status"]=="cap":
            continue
        if stage=="discover":
            prompt= p.DISCOVERY
            packet=basic
        else:
            fork=case["check"][stage]
            pool=fork["offers"]
            packet=dict(basic,draft=p.public_pairs(draft,pos),offers=p.public_pairs(pool,pos))
            prompt=challenge.PROMPT if stage=="challenge" else p.REVIEW+(p.INDEPENDENT if stage=="direct" else p.CONTEST)
            records=fork["cases"].values() if stage=="challenge" else fork["cases"]
            for v in records:
                for tag in ("at","effect","before"):
                    ref=v.get(tag)
                    if ref:
                        i,off,n,h=ref
                        assert bind(i,trace.events[i]["text"][off:off+n])==ref
                        anchor_count+=1
        request=io.read(box/"REQUEST.json")
        assert request["messages"]==[{"role":"system","content":prompt},{"role":"user","content":io.canonical(packet).decode()}]
        req=dict(model="deepseek-flash",temperature=0.0,max_tokens=4096,thinking={"type":"disabled"},
                 response_format={"type":"json_object"},**request)
        receipt,=io.read(next(box.glob("attempt_*/api.json")))["receipts"]
        assert io.key(req)==receipt["request_hash"]==meter["request"]
        assert not receipt["dry_run"] and receipt["requested_model"]=="deepseek-flash"
    return sum(m["status"]!="cap" for m in case["tail"].values()),anchor_count


def measure_rejections(case,truth):
    a=case["outputs"]
    counts=Counter(traces=1,usable_five=int(case["eligible"]),proposed=len(case["proposals"]))
    if not case["eligible"]:
        return dict(counts)
    floor=main.as_set(a["floor"])
    novel=main.as_set(case["proposals"])-floor
    counts.update(new_tp=len(novel & truth),new_fp=len(novel-truth))
    block=case["check"]["challenge"]
    values=block["offers"]
    for k,pair in values.items():
        suffix="tp" if tuple(pair) in truth else "fp"
        check=block["cases"].get(k,{"status":"open","raw":"open"})
        counts[check["status"]+"_"+suffix]+=1
        if check["raw"]!=check["status"]:
            counts["failed_binding_"+suffix]+=1
    for comp in ("blind3","peer","direct","positive_only"):
        previous=main.as_set(a[comp])
        current=main.as_set(a["challenge"])
        additions,removals=current-previous,previous-current
        counts.update({comp+"_added_tp":len(additions&truth),comp+"_added_fp":len(additions-truth),
                       comp+"_removed_tp":len(removals&truth),comp+"_removed_fp":len(removals-truth)})
    for name in ("no_veto","no_priority","unbound"):
        counts[name+"_changed"]+=a[name]!=a["challenge"]
    return dict(counts)


def grade(dest):
    seal=io.read(full.OUT/"FRESH_SEALED.json")
    assert seal["protocol"]==io.sha(full.OUT/"FRESH_PROTOCOL.json")
    assert seal["online_lineage"]==io.sha(full.OUT/"replay/LINEAGE.json")
    front,rows,tax=base.target_inputs.trail_context()
    spec=front.protocol(io.TRAIL)
    labels=io.read(io.TRAIL/"SCORING_INPUTS.json")
    samples=io.read(base.OUT/"INPUTS.json")["sample"]
    cats=labels["categories"]
    sys.path.insert(0,str(io.TRAIL/"scripts"))
    from evaluate import label_at
    from location_protocol import mapped_pairs
    sys.path.insert(0,str(base.ROOT/"scripts/trail_sauron_full_20261120"))
    from score_full import geometry
    sauron=io.read(base.ROOT/"runs/trail_sauron_full117_20261120_01/PREDICTIONS.json")
    by={d:{} for d in full.DRAWS}
    mapped={d:{} for d in full.DRAWS}
    costs={d:{} for d in full.DRAWS}
    mechanisms,coordinates,details,paths={d:{} for d in full.DRAWS},[],{},{}
    wires,anchors=0,0
    physical={d:Counter() for d in full.DRAWS}
    historic_native={m["id_hash"] for v in io.read(base.TRANSFER/"TARGET_PREFIXES.json")["trail"].values()
                     for case in v.values() for m in case["meters"] if m.get("id_hash")}
    for d in full.DRAWS:
        assert seal["cases"][d]==io.key([io.sha(full.OUT/"live"/d/"cases"/(r["case"]+".json")) for r in spec["cases"]])
    for r in spec["cases"]:
        c=r["case"]
        _,truth=label_at(scoring.TRUTH,c,labels)
        events=front.events_for(io.RAW_TRAIL,r)
        geom=geometry(events)
        trace=base.target_inputs.trace_for("trail",c)
        positions={e["identifier"]:i for i,e in enumerate(trace.events)}
        enc=lambda ps:[[positions[x],tax["categories"].index(y)] for x,y in ps]
        view={}
        portable={}
        details[c]={}
        for d in full.DRAWS:
            case=io.read(full.OUT/"live"/d/"cases"/(c+".json"))
            q,n=audit_tail(c,d,case,trace,tax)
            wires+=q
            anchors+=n
            modes={**case["outputs"],"sauron_native":sauron[c]["conditions"]["author"]["pairs"],
                   "sauron_seven":sauron[c]["conditions"]["within_seven"]["pairs"]}
            by[d][c]=modes
            mapped[d][c]={arm:mapped_pairs(values,geom,events)[0] for arm,values in modes.items()}
            view[d]={m:[[x,cats.index(y)] for x,y in v] for m,v in modes.items()}
            mechanisms[d][c]=measure_rejections(case,truth)
            native=case["native"]
            assert not historic_native.intersection(m.get("id_hash") for m in native.values())
            debit=lambda m:m["tokens"]+m["liability"]
            five=sum(map(debit,case["prefix"]))
            tail=case["tail"]
            reader=tail.get("discover",{}).get("debit",0)
            budget=dict(peer=sum(map(debit,native.values())),blind3=five+reader)
            calls=dict(peer=len(native),blind3=len(case["prefix"])+int("discover" in tail))
            for mode in ("direct","graph","challenge"):
                budget[mode]=five+reader+tail.get(mode,{}).get("debit",0)
                calls[mode]=calls["blind3"]+int(mode in tail)
            for key,value in budget.items():
                assert value<=360000 and calls[key]<=7
                costs[d].setdefault(key,Counter()).update(debit=value,slots=calls[key],cases=1)
            details[c][d]=dict(mechanism=mechanisms[d][c],outputs=modes,fees=budget,native_calls=len(native),
                               eligible=case["eligible"],incoming=case["incoming"])
            physical[d].update(traces=1,native_slots=len(native),eligible=int(case["eligible"]),
                               tail_slots=len(tail),peer_revised=case["outputs"]["peer"]!=case["outputs"]["floor"])
            portable[d]=dict(floor=enc(case["outputs"]["floor"]),extra=enc(case["extra"]),found=enc(case["proposals"]),
                eligible=case["eligible"],requests={k:v["request"] for k,v in tail.items()},checks={},
                decisions={k:io.key(v) for k,v in case["outputs"].items() if k not in ("peer","floor")})
            for k,v in case["check"].items():
                portable[d]["checks"][k]=v["cases"]
        paths[r["raw_blob"]]=dict(draws=portable,source_hash=samples[c]["sources"])
        coordinates.append(main.encode_case(labels["labels"][c]["blob"],samples[c]["phase"],view))
    grades,groups,families=official(by)
    transformed,_,_=official(mapped)
    groups["development"]=[c for c,r in samples.items() if r["phase"]=="development"]
    scores=grading.counts("trail",grades,groups)
    mapped_scores=grading.counts("trail",transformed,groups)
    options=("peer","blind3","direct","graph","positive_only","no_veto","no_priority","unbound","sauron_native")
    comparisons=scoring.contrasts(grades,groups,families,options,("joint","precision"),candidate="challenge")
    static={}
    for name,controls in (("blind3",("peer",)),("direct",("peer","blind3")),("graph",("peer","direct"))):
        static[name]=scoring.contrasts(grades,groups,families,controls,("joint","precision"),candidate=name)
    mechanism={d:{} for d in full.DRAWS}
    for d in full.DRAWS:
        for g,ids in groups.items():
            agg=Counter()
            for c in ids:
                agg.update(mechanisms[d][c])
                details[c][d]["official"]=grades[d][c]
            mechanism[d][g]=dict(agg)
    def vs_peer(name):
        x=comparisons if name=="challenge" else static[name]
        return (x["all"]["peer"]["joint"]["ci95_pp"][0]>0 and all(
            v["delta_pp"]>0 if k=="joint" else v["delta_pp"]>=0 for g in ("all","confirm")
            for k in ("joint","precision") for v in x[g]["peer"][k]["draws"].values()))
    value=(comparisons["all"]["blind3"]["precision"]["delta_pp"]>0 and all(
        scores[d]["all"]["challenge"]["fp"]<scores[d]["all"]["blind3"]["fp"] and
        scores[d]["all"]["challenge"]["joint"]>=scores[d]["all"]["blind3"]["joint"]-1 for d in full.DRAWS))
    results=dict(scores=scores,mapped_scores=mapped_scores,comparisons=comparisons,other_comparisons=static,
        mechanism=mechanism,fees=costs,physical_by_draw=physical,receipts=seal,request_bodies_verified=wires,
        source_coordinates=anchors,historic_five_ids_excluded=len(historic_native),
        vs_peer={m:vs_peer(m) for m in ("challenge","direct","graph","blind3")},value_over_six=value)
    patch={k:labels["syntax_repair"][k] for k in ("original_sha256","effective_sha256","deleted_byte_index")}
    io.save(dest/"FRESH_RESULTS.json",results)
    io.save(dest/"FRESH_COORDS.json",dict(categories=cats,syntax_repair=patch,cases=coordinates))
    io.save(dest/"FRESH_PATHS.json",paths)
    io.save(dest/"FRESH_CASES.json",details)
    for d in full.DRAWS:
        print(d,{k:[scores[d]["all"][k][s] for s in ("joint","precision","fp")] for k in
                 ("peer","blind1","blind2","blind3","challenge","direct","graph","positive_only")},flush=True)
    print("Against peer",results["vs_peer"],"additional seventh-call criterion",value)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest",type=Path,default=full.OUT)
    grade(cli.parse_args().dest)
