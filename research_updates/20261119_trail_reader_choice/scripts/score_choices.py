"""Grade a complete pair of GAIA runs from the original annotation files."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment

RIVALS = ("peer","anchor","order_graph","manual_graph")
CONTRASTS = {
    **{"fitted_vs_"+name:("fitted_graph",name) for name in RIVALS},
    "online_vs_fitted":("online_graph","fitted_graph"),
    "fitted_vs_flat":("fitted_graph","fitted_flat"),
    "order_vs_flat":("order_graph","order_flat"),
    "fitted_flat_vs_order_flat":("fitted_flat","order_flat"),
    "manual_vs_order":("manual_graph","order_graph"),
    "fitted_vs_no_local":("fitted_graph","no_local_graph"),
    "fitted_vs_no_transfer":("fitted_graph","no_reassignment"),
    "fitted_vs_no_joint":("fitted_graph","no_joint"),
    "anchor_vs_peer":("anchor","peer"),
}


def cohorts(protocol, base, annotations):
    design = set(protocol["folds"]["design"])
    return {"all":protocol["cases"], **protocol["folds"],
            "outside_design_101":[c for c in protocol["cases"] if c not in design],
            "official_unpatched_116":[r["case"] for r in base["cases"]
                                      if r["reference_case"] != annotations["syntax_repair"]["case"]]}


def geometry(events):
    index = {e["span_id"]:i for i,e in enumerate(events)}
    return {"kinds":[e["structure"]["kind"] for e in events],
            "nodes":[[index.get(e["structure"].get("parent")),[]] for e in events]}


def check_matrix(predictions, protocol):
    names = ["draft","floor",*protocol["controls"],*experiment.ABLATIONS]
    assert set(predictions) == set(protocol["draws"])
    for collection in predictions.values():
        assert set(collection) == set(protocol["cases"])
        for by_arm in collection.values():
            assert set(by_arm) == set(names)
            for pairs in by_arm.values():
                assert len(pairs) == len(set(map(tuple,pairs)))
    return names


def measure_study(kit, parent, traces, labels, predictions):
    experiment.load_code(parent)
    from evaluate import interval, label_at
    from indexed_portable import averages, measurement
    from location_protocol import mapped_pairs
    protocol, base = experiment.check(kit,parent)
    names = check_matrix(predictions,protocol)
    annotations = experiment.read(parent / "SCORING_INPUTS.json")
    folds = cohorts(protocol,base,annotations)
    cases, submitted, measured = {}, {}, {}
    for row in base["cases"]:
        case = row["case"]
        events = experiment.front.events_for(traces,row)
        geom = geometry(events)
        _,gold = label_at(labels,case,annotations)
        result = cases[case] = {"gold":sorted(gold),"by_view":{}}
        for view in ("native","mapped"):
            draws = result["by_view"][view] = {}
            for draw in protocol["draws"]:
                draws[draw] = {}
                for name, pairs in predictions[draw][case].items():
                    found = set(map(tuple, pairs if view == "native" else mapped_pairs(pairs,geom,events)[0]))
                    values = measurement(gold,found)
                    submitted[case,view,draw,name] = found
                    measured[case,view,draw,name] = values
                    draws[draw][name] = dict(joint=values[0], precision=values[1],location=values[2],
                                             tp=len(gold&found), fp=len(found-gold), fn=len(gold-found))
    summaries = {}
    for view in ("native","mapped"):
        summaries[view] = {}
        for draw in protocol["draws"]:
            summaries[view][draw] = {}
            for fold,cohort in folds.items():
                methods, comparisons = {}, {}
                for name in names:
                    avg = averages([measured[c,view,draw,name] for c in cohort], annotations["categories"])
                    tally = {k:sum(cases[c]["by_view"][view][draw][name][k] for c in cohort) for k in ("tp","fp","fn")}
                    methods[name] = dict(joint=avg["location_category_joint"],precision=avg["pair_precision"],
                                         location=avg["location_accuracy"],category_f1=avg["weighted_category_f1"],**tally)
                for key,(left,right) in CONTRASTS.items():
                    counts = Counter()
                    wins, losses = [], []
                    for c in cohort:
                        a, b = (submitted[c,view,draw,n] for n in (left,right))
                        g = set(cases[c]["gold"])
                        gained, lost = a-b, b-a
                        counts.update(gained_true=len(gained & g), lost_true=len(lost & g),
                                      new_false=len(gained-g),cleared_false=len(lost-g))
                        diff = len(a & g) - len(b & g)
                        if diff > 0:
                            wins.append(c)
                        if diff < 0:
                            losses.append(c)
                    comparisons[key] = dict(joint=methods[left]["joint"]-methods[right]["joint"],
                                            precision=methods[left]["precision"]-methods[right]["precision"],
                                            wins=wins,losses=losses,**counts)
                summaries[view][draw][fold] = dict(n=len(cohort),methods=methods,comparisons=comparisons)
    paired, adoption, online = {}, [], []
    for fold in protocol["primary_folds"]:
        paired[fold] = {}
        for key,(left,right) in CONTRASTS.items():
            diffs = []
            for c in folds[fold]:
                values = cases[c]["by_view"]["native"]
                diffs.append(tuple(mean(v[left][k]-v[right][k] for v in values.values()) for k in ("joint","precision")))
            paired[fold][key] = dict(joint=mean(x[0] for x in diffs), precision=mean(x[1] for x in diffs),
                                     interval95=interval(diffs))
        for draw in protocol["draws"]:
            table = summaries["native"][draw][fold]["comparisons"]
            for rival in RIVALS:
                contrast = table["fitted_vs_"+rival]
                adoption.append(dict(draw=draw,fold=fold,rival=rival,
                                     passed=contrast["joint"]>0 and contrast["precision"]>=0))
            contrast = table["online_vs_fitted"]
            online.append(dict(draw=draw,fold=fold,passed=contrast["joint"]>0,
                               precision_delta=contrast["precision"]))
    return cases, dict(views=summaries,paired=paired,adoption_checks=adoption,online_checks=online,
                       promote=all(r["passed"] for r in adoption),online_gain=all(r["passed"] for r in online),
                       scoring_inputs_sha256=experiment.sha(parent/"SCORING_INPUTS.json"))


def mechanism(pred, data, meters):
    stats = {}
    for draw,collection in data.items():
        arms, changes = {}, {}
        flow = Counter()
        for case,record in collection.items():
            shared = record["shared"]
            rendered = {}
            details = record["details"]
            for name,entry in details.items():
                acc = arms.setdefault(name,Counter())
                calls = [meters[draw][case][h] for h in entry["calls"]]
                acc["logical_calls"] += len(calls)
                acc["logical_tokens"] += sum(r["tokens"] for r in calls)
                acc["liabilities"] += sum(r["liability"] for r in calls)
                acc["complete_valid_seven"] += int(len(calls)==7 and all(r["status"]=="COMPLETE" and r["valid"] for r in calls))
                if name in ("peer","schema_peer"):
                    reads=entry.get("edits",{}).get("reads",[])
                    acc["returned_native_reads"]+=len(reads)
                    acc["returned_original_chars"]+=sum(b-a for _,a,b,_,_ in reads)
                if name not in experiment.ARMS or not shared:
                    continue
                plan = shared["plan"]
                selected = entry["selected"]
                fetched = experiment.reader.execute(plan,selected,lambda q:shared["purchased"][str(q["id"])])
                ranges = {(r["node"],r["start"],r["end"]) for r in fetched["reads"]}
                rendered[name] = (selected,ranges,entry["calls"][-1])
                acc["charged_queries"] += fetched["lookups"]
                acc["returned_original_chars"] += fetched["source_characters"]
                acc["tested_pairs"] += len(fetched["tests"])
                acc["both_usable"] += sum(t["usable"] for t in fetched["tests"])
                acc["usable_with_new_text"] += sum(t["usable"] and t["novel"] for t in fetched["tests"])
                acc.update(entry["counts"])
                for edit in entry["changes"]:
                    acc["edits_"+edit["verdict"]] += 1
                    acc["pairs_added"] += len(edit["add"])
                    acc["pairs_dropped"] += len(edit["drop"])
            if not shared:
                flow["missing_prefix"] += 1
                continue
            plan = shared["plan"]
            flow["with_observations"] += 1
            flow["proposed_valid_pairs"] += len(plan["pairs"])
            flow["available_slots"] += plan["count"]
            flow["over_subscribed"] += int(len(plan["pairs"])>plan["count"])
            flow["online_feedback_credits"] += sum(x[2] for x in record["feedback"]["online_graph"])
            for key in ("fitted_vs_order_graph","fitted_vs_manual_graph","online_vs_fitted",
                        "fitted_vs_flat","order_vs_flat","fitted_flat_vs_order_flat"):
                left,right=CONTRASTS[key]
                a,b=rendered[left],rendered[right]
                tally=changes.setdefault(key,Counter())
                tally["ordered_ids_differ"]+=int(a[0]!=b[0])
                tally["selected_set_differs"]+=int(set(a[0])!=set(b[0]))
                tally["source_window_set_differs"]+=int(a[1]!=b[1])
                tally["final_request_differs"]+=int(a[2]!=b[2])
                tally["final_prediction_differs"]+=int(pred[draw][case][left]!=pred[draw][case][right])
        stats[draw]=dict(arms=arms,flow=flow,comparisons=changes)
    return stats


def independent(args):
    experiment.load_code(args.parent)
    protocol,base = experiment.check(args.kit,args.parent)
    assert experiment.read(args.out/"CHOICE_SPEC.json")==experiment.sha(args.kit/"PROTOCOL.json")
    assert experiment.read(args.out/"RUN_SPEC.json")["protocol"]==experiment.digest(base)
    area=args.out/("reader_choice_replay" if args.replay else "reader_choice_live")
    predictions={}
    for draw,physical in protocol["draws"].items():
        entries={}
        for case in protocol["cases"]:
            rec=experiment.read(area/"records"/physical/(case+".json"))
            assert (rec["case"],rec["physical"])==(case,physical)
            entries[case]=rec["prediction"]
        predictions[draw]=entries
    _,scores=measure_study(args.kit,args.parent,args.traces,args.labels,predictions)
    result=dict(predictions_sha256=experiment.digest(predictions),**scores)
    dest=area/"MY_SCORES.json"
    if dest.exists():
        assert experiment.read(dest)==result
    else:
        experiment.save(dest,result)
    print(dest,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for field in ("parent","traces","labels","out"):
        cli.add_argument("--"+field,type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    independent(cli.parse_args())
