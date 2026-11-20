"""Trace each accepted local edit to its native correct, missed or spurious pair."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment


def audit(kit,parent):
    experiment.load_code(parent)
    protocol,base=experiment.check(kit,parent)
    read=experiment.read
    assert all(experiment.sha(kit/n)==v for n,v in read(kit/"FROZEN.json").items())
    pred=read(kit/"PREDICTIONS.json")
    records=experiment.previous.decode(read(kit/"EVIDENCE.json"))
    graded=read(kit/"CASES.json")
    out={}
    for draw in protocol["draws"]:
        by_verdict=defaultdict(Counter)
        by_category=defaultdict(Counter)
        localized=[]
        for row in base["cases"]:
            c=row["case"]
            gold=set(map(tuple,graded[c]["gold"]))
            locations={sid for sid,_ in gold}
            ptr=set(map(tuple,pred[draw][c]["no_local_graph"]))
            details=records[draw][c]["details"]["fitted_graph"]
            case=[]
            for change in details.get("changes",[]):
                verdict=change["verdict"]
                bucket=by_verdict[verdict]
                bucket["accepted_edits"]+=1
                actions=[]
                for key in ("add","drop"):
                    for sid,cat in change[key]:
                        pair=(sid,cat)
                        hits=pair in gold
                        reason="true" if hits else "wrong_category_at_gold_span" if sid in locations else "unannotated_span"
                        bucket[key+"_"+reason]+=1
                        by_category[cat][key+"_"+reason]+=1
                        if key=="add":
                            assert pair not in ptr
                            ptr.add(pair)
                        else:
                            assert pair in ptr
                            ptr.remove(pair)
                        actions.append([key,sid,cat,reason])
                case.append(dict(relation=change["relation_id"],verdict=verdict,
                                 source_atom=change["source"],target_atom=change["target"],actions=actions))
            if case:
                localized.append(dict(case=c,edits=case))
            assert ptr==set(map(tuple,pred[draw][c]["fitted_graph"]))
        out[draw]=dict(by_verdict=dict(by_verdict),by_category=dict(by_category),cases=localized)
    dest=kit/"ACTION_AUDIT.json"
    if not dest.exists():
        experiment.save(dest,out)
    assert experiment.digest(read(dest))==experiment.digest(out)
    comparisons={}
    for draw in protocol["draws"]:
        groups={}
        for left,right in (("fitted_graph","order_graph"),("fitted_graph","manual_graph"),("online_graph","fitted_graph")):
            strata=defaultdict(Counter)
            for row in base["cases"]:
                c=row["case"]
                record=records[draw][c]
                plan=record["shared"].get("plan")
                if plan is None:
                    group="missing_upstream"
                else:
                    def selected(name):
                        info=record["details"][name]
                        receipt=experiment.reader.execute(plan,info["selected"],lambda q:record["shared"]["purchased"][str(q["id"])])
                        return info["calls"][-1],set(info["selected"]),{(x["node"],x["start"],x["end"]) for x in receipt["reads"]}
                    a,b=selected(left),selected(right)
                    group=("identical_request" if a[0]==b[0] else "different_source_ranges" if a[2]!=b[2]
                           else "same_ranges_different_relations" if a[1]!=b[1] else "same_relations_and_ranges_changed_order")
                h=strata[group]
                m=graded[c]["by_view"]["native"][draw]
                h["cases"]+=1
                h["sum_trace_joint_delta"]+=m[left]["joint"]-m[right]["joint"]
                h["sum_trace_precision_delta"]+=m[left]["precision"]-m[right]["precision"]
                h["net_correct_pairs"]+=m[left]["tp"]-m[right]["tp"]
                h["net_false_pairs"]+=m[left]["fp"]-m[right]["fp"]
            assert sum(v["cases"] for v in strata.values())==len(protocol["cases"])
            groups[left+"_vs_"+right]=dict(strata)
        comparisons[draw]=groups
    source_file=kit/"SOURCE_ORDER_AUDIT.json"
    if not source_file.exists():
        experiment.save(source_file,comparisons)
    assert experiment.digest(read(source_file))==experiment.digest(comparisons)
    print({d:rec["by_verdict"] for d,rec in out.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    cli.add_argument("--parent",type=Path,required=True)
    audit(**vars(cli.parse_args()))
