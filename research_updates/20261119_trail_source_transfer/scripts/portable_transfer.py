"""Rebuild the coordinate methods from official GAIA traces, score all arms, or make a fresh final call."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import source_transfer as method
if (HERE/"indexed_portable.py").exists():
    import indexed_portable as util
else:
    sys.path.insert(0,str(HERE.parent/"trail_indexed_20261119"))
    import portable as util
from location_protocol import mapped_pairs


def bundle(root):
    protocol = util.read(root/"PROTOCOL.json")
    assert util.sha(root/"PROTOCOL.json") == util.read(root/"PROTOCOL_FROZEN.json")["sha256"]
    assert util.sha(root/"PUBLIC_INDEX.json") == protocol["public_index_sha256"]
    assert util.sha(root/"PRIOR_CITATIONS.json") == protocol["prior_citations_sha256"]
    for source in (Path(method.__file__),Path(method.policy.__file__)):
        expected, = (v for k,v in protocol["code"].items() if k.endswith("/"+source.name))
        assert util.sha(source)==expected
    index, notes = util.read(root/"PUBLIC_INDEX.json"),util.read(root/"PRIOR_CITATIONS.json")
    rows = {r["case"]:r for r in protocol["cases"]}
    assert set(rows)==set(notes)==set(index["cases"]) and len(rows)==117
    return protocol,index,notes,rows


def request(desc, notes, events, tax, group, row):
    req, _, atoms, _ = method.build(desc, notes, events, tax, group=="anchor")
    body = dict(model="deepseek-flash",messages=req["messages"],stream=False,temperature=0,max_tokens=4096,
                response_format={"type":"json_object"},thinking={"type":"disabled"})
    reserve = len(util.canonical(req["messages"]))+256+4096
    assert row["requests"][group] == dict(hash=util.digest(body),reserve=reserve)
    return req,body,reserve,atoms


def verify(args):
    root = args.experiment
    protocol,idx,notes,rows = bundle(root)
    get = lambda n: util.read(root/n)
    freeze,verdicts,pred,act = (get(n) for n in ("FROZEN.json","INDEXED_VERDICTS.json","PREDICTIONS.json","ACTIVITY.json"))
    assert all(util.sha(root/n)==h for n,h in freeze.items())
    scores,golds,meter = (get(n) for n in ("SCORES.json","CASES.json","RECEIPTS_HASHED.json"))
    assert util.sha(root/"CASES.json")==scores["coordinates_sha256"] and freeze["PREDICTIONS.json"]==scores["predictions_sha256"]
    assert freeze["PROTOCOL.json"]==scores["protocol_sha256"] and util.sha(root/"PREVIOUS_IDS_HASHED.json")==protocol["previous_ids"]
    ids,prior,requests = set(),set(get("PREVIOUS_IDS_HASHED.json")),set()
    complete_budget,physical,checks = Counter(),Counter(),Counter()
    for ledger in meter["draws"].values():
        assert set(ledger)=={v["hash"] for r in rows.values() for v in r["requests"].values()}
        for rec in ledger.values():
            physical[rec["status"]]+=1
            if rec["status"]=="COMPLETE":
                ident=rec["response_id_sha"]
                assert ident and ident not in ids and ident not in prior and rec["response"] and rec["model"]==protocol["model"]
                ids.add(ident)
                assert rec["prompt"]+rec["completion"]==rec["tokens"]
                complete_budget.update(prompt_tokens=rec["prompt"],completion_tokens=rec["completion"],total_tokens=rec["tokens"])
    assert physical==scores["physical_status"] and sum(physical.values())==protocol["physical_slots"]
    assert all(v==meter["known"][k]==scores["known"][k] for k,v in complete_budget.items())
    percase, pair_counts = {},{}
    for case, row in rows.items():
        desc,ev = util.raw_case(args.traces,row,idx)
        actual_gold = util.gold_pairs(args.labels,case,golds[case],scores["canonical_categories"],scores["malformed_label"])
        assert len(notes[case])==len(desc["draft"])
        for mode in ("bare","anchor"):
            _,body,_,atoms = request(desc,notes[case],ev,idx["taxonomy"],mode,row)
            requests.add(util.digest(body))
            checks["request_bodies_rebuilt"]+=1
            for draw in protocol["draws"]:
                for v in (("open","full") if mode=="bare" else method.VARIANTS):
                    arm=mode+"_"+v
                    out,actions,refusals,invalid=method.decide(desc,notes[case],ev,idx["taxonomy"],verdicts[case][draw][mode],mode=="anchor",v)
                    stat=act[case][draw][arm]
                    assert out==list(map(tuple,pred[case][draw][arm])) and actions==stat["accepted"]
                    assert refusals==stat["vetoes"] and invalid==stat["parse_rejections"]
                    if v=="full":
                        for a in actions:
                            for i in [a["at"],*a["supports"]]:
                                source=atoms[i]
                                assert source["text"]==ev[source["node"]]["content"][source["start"]:source["end"]]
                                checks["full_arm_accepted_citations_checked"]+=1
                    checks["decisions_rebuilt"]+=1
        for draw in protocol["draws"]:
            for group,name in (("peer","peer"),("schema","schema"),("bare","bare_full"),("anchor","anchor_full")):
                rec=meter["draws"][draw][row["requests"][group]["hash"]]
                prefix=row["peer_prefix_tokens" if group=="peer" else "prefix_tokens"]
                assert act[case][draw][name]["logical_known_tokens"]==prefix+rec["tokens"]
                assert prefix+rec["tokens"]+rec["unreported_reserve"]<=protocol["logical_token_cap"]
            for arm,native in {"draft":pred[case]["draft"],**pred[case][draw]}.items():
                mapped,_=mapped_pairs(native,desc,ev)
                for view,coords in (("native",native),("mapped",mapped)):
                    pairs=set(map(tuple,coords))
                    assert len(pairs)==len(coords)
                    percase[view,draw,case,arm]=util.measurement(actual_gold,pairs)
                    pair_counts[view,draw,case,arm]=(len(pairs&actual_gold),len(pairs-actual_gold),len(actual_gold-pairs))
    for view,draws in scores["views"].items():
        for d,groups in draws.items():
            folds={"all":list(rows),**protocol["folds"],"official_unpatched_116":[c for c,r in rows.items() if r["reference_case"]!=scores["malformed_label"]["case"]],
                   "complete_all_arms":[c for c in rows if all(act[c][d][a]["status"]=="COMPLETE" for a in ("peer","schema","bare_full","anchor_full"))]}
            for g,row in groups.items():
                cases=folds[g]
                assert len(cases)==row["n"]
                for a,record in row["scores"].items():
                    actual=util.averages([percase[view,d,c,a] for c in cases],scores["canonical_categories"])
                    assert all(math.isclose(actual[k],v,abs_tol=1e-12) for k,v in record.items())
                    counts=tuple(sum(pair_counts[view,d,c,a][i] for c in cases) for i in range(3))
                    assert counts==tuple(row["counts"][a][k] for k in ("tp","fp","fn"))
                    checks["score_rows_regraded"]+=1
                for key,v in row["contrasts"].items():
                    a,b=key.split("_minus_")
                    change={c:percase[view,d,c,a][0]-percase[view,d,c,b][0] for c in cases}
                    assert math.isclose(sum(change.values())/len(cases),v["joint_delta"],abs_tol=1e-12)
                    assert {c for c,x in change.items() if x>0}==set(v["wins"])
                    assert {c for c,x in change.items() if x<0}==set(v["losses"])
    for a,entry in scores["promotion"].items():
        tests=[]
        for d in protocol["draws"]:
            for g in ("all","confirm"):
                s=scores["views"]["native"][d][g]["scores"]
                for b in ("peer","schema"):
                    j=s[a]["location_category_joint"]-s[b]["location_category_joint"]
                    p=s[a]["pair_precision"]-s[b]["pair_precision"]
                    tests.append(dict(draw=d,fold=g,reference=b,joint_delta=j,precision_delta=p,passed=j>0 and p>=0))
        assert tests==entry["comparisons"] and all(t["passed"] for t in tests)==entry["passed"]
    smoke=get("PORTABLE_SLOT.json")
    assert smoke["case"]==protocol["portable_draw_C_bare"] and smoke["response"]==meter["draws"]["C"][smoke["hash"]]["response"]
    return dict(passed=True,traces=len(rows),receipts=sum(physical.values()),unique_complete_ids=len(ids),
                distinct_candidate_bodies=len(requests),**checks,promotion={m:r["passed"] for m,r in scores["promotion"].items()},scores_sha256=util.sha(root/"SCORES.json"))


def read_wire(folder, h, model):
    record, = util.read(folder/"api.json")["receipts"]
    assert record["request_hash"]==h and not record["automatic_retry"] and not record.get("budget_overrun")
    if record["status"]!="COMPLETE":
        assert record["status"] in ("UNKNOWN","IN_FLIGHT","REJECTED_INPUT_LIMIT")
        return {},record
    path = folder/record["wire_response_file"]
    assert util.sha(path)==record["response_sha256"]
    wire=util.read(path)
    assert wire["id"]==record["response_id"] and wire["model"]==record["response_model"]==model
    assert wire["usage"]["total_tokens"]==record["usage"]["total_tokens"]
    if not record.get("output_valid",True):
        return {},record
    parsed=json.loads(wire["choices"][0]["message"]["content"])
    assert util.digest(parsed)==record["parsed_response_hash"]
    return parsed,record


def run_candidates(args):
    protocol,idx,notes,rows=bundle(args.experiment)
    selected=list(rows) if args.case=="all" else [args.case]
    if any(case not in rows for case in selected):
        raise ValueError("Unknown trace identifier")
    variant=args.variant
    if args.arm=="bare" and variant not in ("open","full"):
        raise ValueError("The registered bare decoders are open and full.")
    if args.command=="request" and len(selected)!=1:
        raise ValueError("Select one case per request export.")
    if args.command=="fresh":
        from transport import HTTPConfig,HTTPDiagnosisProvider
        pin, = (v for k,v in protocol["code"].items() if k.endswith("/transport.py"))
        assert util.sha(HERE/"transport.py")==pin
        spec=dict(protocol=util.sha(args.experiment/"PROTOCOL.json"),arm=args.arm,variant=variant,cases=selected)
        start=args.out/"FRESH_PROTOCOL.json"
        if start.exists():
            if util.read(start)!=spec:
                raise ValueError("The output directory belongs to a different run.")
        else:
            args.out.mkdir(parents=True,exist_ok=True)
            if any(args.out.iterdir()):
                raise ValueError("Choose an empty output directory.")
            with start.open("x",encoding="utf8") as f:
                json.dump(spec,f)
    counts,statuses,results=Counter(),Counter(),{}
    for c in selected:
        row=rows[c]
        desc,ev=util.raw_case(args.traces,row,idx)
        req,body,reserve,_=request(desc,notes[c],ev,idx["taxonomy"],args.arm,row)
        h=util.digest(body)
        if args.command=="request":
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open("xb") as stream:
                stream.write(util.canonical(body))
            return dict(case=c,arm=args.arm,sha256=util.sha(args.out))
        directory=(args.out/c) if args.command=="fresh" else args.journal
        journal=directory/"api.json"
        if args.command=="fresh" and not journal.is_file():
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raise ValueError("A new provider call requires DEEPSEEK_API_KEY.")
            client=HTTPDiagnosisProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=reserve,max_output_tokens=4096,
                model=protocol["model"],timeout_seconds=120,journal_path=str(journal),retain_response_body=True,response_mode="json_object"))
            assert client.prepare(req)==(body,reserve)
            try:
                client.generate(req)
            except (ValueError,RuntimeError):
                if not journal.is_file() or not util.read(journal).get("receipts"):
                    raise
        answer,record=read_wire(directory,h,protocol["model"])
        status=record["status"]
        statuses[status]+=1
        if status=="COMPLETE":
            counts["known_tokens"]+=record["usage"]["total_tokens"]
        else:
            counts["unreported_reserve"]+=record["reserved_tokens"]
        pairs,*_=method.decide(desc,notes[c],ev,idx["taxonomy"],answer,args.arm=="anchor",variant)
        results[c]=pairs
    if args.command=="replay":
        case,=selected
        return dict(case=case,arm=args.arm,variant=variant,pairs=results[case],statuses=dict(statuses),**counts)
    util.save(args.out/"PREDICTIONS.json",results)
    util.save(args.out/"FROZEN.json",dict(protocol=spec["protocol"],predictions=util.sha(args.out/"PREDICTIONS.json")))
    summary=dict(cases=len(results),statuses=dict(statuses),**counts,actual_cny=None)
    if args.labels:
        scores=util.read(args.experiment/"SCORES.json")
        labels=util.read(args.experiment/"CASES.json")
        sample=[util.measurement(util.gold_pairs(args.labels,c,labels[c],scores["canonical_categories"],scores["malformed_label"]),results[c]) for c in selected]
        summary["metrics"]=util.averages(sample,scores["canonical_categories"])
    util.save(args.out/"SUMMARY.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for command in ("verify","request","fresh","replay"):
        p=commands.add_parser(command)
        p.add_argument("--experiment",type=Path,default=HERE.parent)
        p.add_argument("--traces",type=Path,required=True,help="Official benchmarking/data/GAIA folder")
        if command in ("verify","fresh"):
            p.add_argument("--labels",type=Path,required=command=="verify",help="Official benchmarking/processed_annotations_gaia folder")
        if command=="verify":
            p.add_argument("--record",type=Path,help="Optional destination for the verification receipt")
        else:
            p.add_argument("--case",required=True)
            p.add_argument("--arm",choices=("bare","anchor"),default="anchor")
            p.add_argument("--variant",choices=method.VARIANTS,default="full")
            if command=="replay":
                p.add_argument("--journal",type=Path,required=True,help="One existing case's wire receipt directory")
            else:
                p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="verify":
        result=verify(args)
        if args.record:
            util.save(args.record,result)
    else:
        if args.command=="replay" and args.case=="all":
            parser.error("replay expects one trace and its wire receipt.")
        result=run_candidates(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
