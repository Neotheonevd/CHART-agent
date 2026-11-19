"""Apply a matched tool-outcome graph to all 117 GAIA traces, with labels read only after sealing."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import grounding as rule

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"trail_local_contest_20261118"))
import open_trial as prev
from run_trial import PARENT, ORIGINAL, RT, load, sha, save, verify_origin

OUT=ROOT/"runs/trail_repeated_result117_20261119_01"
FOLDS=prev.RUNS["disjoint"]/"PROTOCOL.json"


def pins():
    return {str(f.relative_to(ROOT)):sha(f) for f in (HERE/"grounding.py",Path(__file__))}


def prepare():
    assert load(PARENT/"OFFLINE_REPLAY_AUDIT.json")["passed"]
    rows=load(PARENT/"COHORT.json")
    folds=load(FOLDS)["folds"]
    all_cases=[r["case"] for r in rows]
    assert len(all_cases)==len(set(all_cases))==117 and set(sum(folds.values(),[]))==set(all_cases)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(n=len(rows),cohort=sha(PARENT/"COHORT.json"),reference=sha(PARENT/"PREDICTIONS.json"),
        collaborator=sha(ORIGINAL/"PREDICTIONS.json"),code=pins(),arms=list(rule.MODES),named_folds=folds,
        fixed_reference="Schema-bound seven-call CoREx end prediction, unchanged requests and replies for all arms.",
        intervention="At most one recurrent action per trace. Find equal complete visible inputs to the same tool in the same agent scope plus the same full output, or the same explicit browser URL and viewport index. If more than one qualifies select the one executed last. Register the last tool span, moving any pre-existing Resource Abuse record on earlier occurrences of that same action.",
        controls="Remove equality of observed outcome, remove same-agent scope, localize to the first occurrence, keep earlier reports and add only, or require at least three occurrences. Compare against identical parent and same-input collaborator.",
        primary="Official macro location/category joint and macro pair precision, both on all 117 and on the pre-existing 77-case split outside the two prior nomination pilots. Print all added and lost hits, false positives and official category F1. Advance only for positive joint and non-decreasing precision against the parent on both cohorts.",
        exposure="Transfer motivated by a repeated unchanged search page in Who&When and prior 24-case TRAIL nominations. Tool field formats and unlabelled input availability were inspected. The existing parent had development exposure to all 117 tasks. No task IDs, label lookup, extra tool reads or new API calls in the predictor.")
    save(OUT/"PROTOCOL.json",protocol);save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def verify():
    p=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    if p["code"]!=pins():
        amendment=load(OUT/"SOURCE_AMENDMENT.json")
        assert amendment["protocol"]==sha(OUT/"PROTOCOL.json") and amendment["original"]==p["code"] and amendment["fixed"]==pins()
    assert p["cohort"]==sha(PARENT/"COHORT.json") and p["reference"]==sha(PARENT/"PREDICTIONS.json")
    assert p["collaborator"]==sha(ORIGINAL/"PREDICTIONS.json")
    return p


def amend_source():
    assert not (OUT/"FROZEN.json").exists() and not (OUT/"SCORES.json").exists()
    old=load(OUT/"PROTOCOL.json")["code"]
    current=pins()
    assert all(old[k]==current[k] for k in old if k.endswith("grounding.py"))
    save(OUT/"SOURCE_AMENDMENT.json",dict(protocol=sha(OUT/"PROTOCOL.json"),original=old,fixed=current,
         reason="The schema-fixed parent retained the shared draft request locally but its physical API receipt is in the original collaborator tree. Use that primary receipt and assert the two stored requests are identical. The initial prediction attempt stopped on its first unverifiable journal, before any output was sealed or scored."))


def predict():
    verify()
    base=load(PARENT/"PREDICTIONS.json")
    out=[]
    for row in load(PARENT/"COHORT.json"):
        case=row["case"]
        folder=PARENT/"cases"/case/"shared_draft/call_00"
        request=load(folder/"REQUEST.json");payload=prev.json.loads(request["messages"][1]["content"])
        origin=ORIGINAL/"cases"/case/"shared_draft/call_00"
        receipt=verify_origin(RT,origin)
        assert load(origin/"REQUEST.json")==request
        catalogue=payload["span_catalogue"]; observed=rule.capture(catalogue)
        order={e["span_id"]:i for i,e in enumerate(load(PARENT/row["file"]))}
        assert [order[e["span"]] for e in catalogue]==sorted(order[e["span"]] for e in catalogue)
        reference=base[case]["full"]
        assert reference["logical_calls"]==7
        arms={};selected={}
        for mode in rule.MODES:
            proof=rule.select(observed,mode)
            proposed=rule.apply(reference["prediction"],proof,mode)
            if proof:
                entry=next(v for v in catalogue if v["span"]==proof["location"])
                win=next(v for v in entry["evidence"] if v["id"]==proof["handle"])
                assert proof["evidence"] in win["text"] and len(proof["matched"])>=2
            native=RT.validate_native_output(proposed,load(PARENT/row["file"]))
            assert native["errors"]==proposed["errors"] and not native["invalid_error_records"]
            arms[mode]=native
            selected[mode]=None if not proof else {k:v for k,v in proof.items() if k!="evidence"}
        out.append(dict(case=case,arms=arms,proofs=selected,request=receipt["request_hash"],reference_case=row["reference_case"],
                        logical_calls=reference["logical_calls"],logical_tokens=reference["tokens"]))
    save(OUT/"PREDICTIONS.json",out)
    save(OUT/"FROZEN.json",dict(predictions=sha(OUT/"PREDICTIONS.json"),protocol=sha(OUT/"PROTOCOL.json")))
    print("Sealed",len(out),"cases, eligible",dict(Counter(m for r in out for m,v in r["proofs"].items() if v)),flush=True)


def grade():
    plan=verify()
    assert sha(OUT/"PREDICTIONS.json")==load(OUT/"FROZEN.json")["predictions"]
    from common import official_categories,official_functions,SCORER_BLOB
    from score_reference import aggregate
    functions=official_functions(["normalize_category","calculate_metrics"]); cats=official_categories()
    labels=prev.base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    table={r["case"]:r for r in load(labels/"ACQUISITION_COMPLETE.json")["files"]}
    patch=load(labels/"SYNTAX_NORMALIZATION.json"); assert sha(labels/patch["effective_relative_path"])==patch["effective_sha256"]
    colleague=load(ORIGINAL/"PREDICTIONS.json")
    rows=[]; native={}; official={}
    for r in load(OUT/"PREDICTIONS.json"):
        case,lc=r["case"],r["reference_case"]
        f=labels/(lc+".json")
        assert sha(f)==table[lc]["sha256"] and prev.base.blob(f.read_bytes())==table[lc]["git_blob_sha"]
        gold=load(labels/patch["effective_relative_path"] if lc==patch["case"] else f)
        def pairs(report):
            return sorted({(e["location"],functions["normalize_category"](e["category"],cats)) for e in report["errors"]})
        arm={};native[case]={};official[case]={}
        for k,v in {**r["arms"],"collaborator":colleague[case]["full"]["prediction"]}.items():
            met=functions["calculate_metrics"](gold,v,cats); independent=RT.native_metrics(gold,v)
            assert met["joint_accuracy"]==independent["location_category_joint"] and met["location_accuracy"]==independent["location_accuracy"]
            arm[k]=dict(joint=met["joint_accuracy"],pair_precision=independent["pair_precision"],pairs=pairs(v))
            native[case][k]=independent;official[case][k]=met
        rows.append(dict(case=case,label_pairs=pairs(gold),arms=arm))
    groups={}; all_rows={r["case"]:r for r in rows}
    for name,ids in {"all":list(all_rows),**plan["named_folds"]}.items():
        records=[all_rows[c] for c in ids];scores={};contrasts={}
        for k in (*rule.MODES,"collaborator"):
            common=aggregate([official[c][k] for c in ids])
            ref=RT.summarize_native([native[c][k] for c in ids])
            assert all(abs(ref[f]-common[f]) < 1e-12 for f in ("location_category_joint","location_accuracy","weighted_category_f1"))
            scores[k]={f:ref[f] for f in ("location_category_joint","pair_precision","weighted_category_f1")}
            contrasts[k]=prev.compare(records,k,"control")
        groups[name]=dict(n=len(ids),scores=scores,paired_vs_control=contrasts)
    result=dict(groups=groups,scorer_git_blob=SCORER_BLOB,per_case=rows,predictions_sha256=sha(OUT/"PREDICTIONS.json"),
                protocol_sha256=sha(OUT/"PROTOCOL.json"),new_model_calls=0,logical_calls_per_arm=7*len(rows),
                actual_increment_cny=0)
    save(OUT/"SCORES.json",result)
    for k in ("all","confirm"):
        group=groups[k];print(k,[(a,round(v["location_category_joint"]*100,4),round(v["pair_precision"]*100,4)) for a,v in group["scores"].items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","amend-source","predict","score"))
    {"prepare":prepare,"amend-source":amend_source,"predict":predict,"score":grade}[p.parse_args().stage]()
