"""Fixed-response counterfactual for span-address binding, with predictions sealed before rescoring."""

import argparse
from collections import Counter
from pathlib import Path
import json

import open_trial as trial
from source_binding import bind


PARENT = trial.RUNS["disjoint"]
OUT = trial.ROOT/"runs/trail_bound_nomination24_20261118_01"
load, save, sha = trial.load, trial.save, trial.sha


def pins():
    return {f.name:sha(f) for f in (Path(__file__),trial.HERE/"source_binding.py",trial.HERE/"open_policy.py")}


def build(original, row, arm):
    case = row["case"]
    b = load(PARENT/"inputs"/(case+".json"))
    events = load(trial.PARENT/row["events"])
    h = row["requests"][arm]["hash"]
    req = load(PARENT/"requests"/(h+".json"))
    rec,raw = trial.base.receipt(PARENT,h)
    fixed,changes = bind(raw,req)
    before,act0 = trial.open_policy.apply(raw,req,b["floor"],events,arm,trial.RT.validate_native_output)
    assert before == original["prediction"] and json.loads(json.dumps(act0)) == original["activity"]
    pred,act = trial.open_policy.apply(fixed,req,b["floor"],events,arm,trial.RT.validate_native_output)
    if not changes:
        assert pred == before and act == act0
    # Source and witness spellings are the only edits allowed to the model proposal.
    restored = json.loads(json.dumps(fixed))
    for v in changes:
        restored["additions"][v["ordinal"]][v["field"]] = v["span"]
    assert restored == raw
    prior_pairs = {(e["location"],e["category"]) for e in before["errors"]}
    new_pairs = {(e["location"],e["category"]) for e in pred["errors"]}
    assert prior_pairs <= new_pairs
    return dict(prediction=pred,changes=changes,accepted_before=len(act0["accepted"]),activity=act,
                request=h,response=rec["response_sha256"],logical_tokens=original["tokens"])


def prepare():
    p = trial.verify(PARENT)
    sealed = load(PARENT/"PREDICTIONS_FROZEN.json")
    assert sha(PARENT/"PREDICTIONS.json") == sealed["predictions"]
    original = load(PARENT/"PREDICTIONS.json")
    OUT.mkdir(parents=True,exist_ok=False)
    plan = dict(n=p["n"],parent_protocol=sealed["protocol"],parent_predictions=sealed["predictions"],
                new_model_calls=0,code=pins(),primary="Report open-arm official joint, precision, recruited hits and false positives after accepting only unique literal matches within the exact displayed span ID. Compare every task and arm to its original strict handle parser. Preserve all prompts, raw model replies, label rules, evidence and other guards.",
                exposure="Post hoc interface repair after the 24-task strict score and inspection of rejected returned address strings. Predictor does not read annotation files. This result cannot retroactively satisfy the previous prospective expansion rule.")
    save(OUT/"PROTOCOL.json",plan)
    cases = {r["case"]:{a:build(original[r["case"]][a],r,a) for a in trial.open_policy.ARMS} for r in p["cases"]}
    save(OUT/"PREDICTIONS.json",cases)
    save(OUT/"FROZEN.json",dict(predictions=sha(OUT/"PREDICTIONS.json"),protocol=sha(OUT/"PROTOCOL.json")))
    print("sealed unchanged model returns",p["actual_new_requests"],"across",len(cases),"tasks")


def score():
    from common import official_categories,official_functions,SCORER_BLOB
    from score_reference import aggregate
    plan, seal = load(OUT/"PROTOCOL.json"),load(OUT/"FROZEN.json")
    assert plan["code"] == pins() and sha(OUT/"PROTOCOL.json") == seal["protocol"] and sha(OUT/"PREDICTIONS.json") == seal["predictions"]
    p = trial.verify(PARENT);fixed=load(OUT/"PREDICTIONS.json");oldpred=load(PARENT/"PREDICTIONS.json")
    originals = {v["case"]:v for v in load(PARENT/"SCORES.json")["per_case"]}
    labels = trial.base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    refs = {r["case"]:r for r in load(labels/"ACQUISITION_COMPLETE.json")["files"]}
    norm = load(labels/"SYNTAX_NORMALIZATION.json")
    assert sha(labels/norm["effective_relative_path"]) == norm["effective_sha256"]
    f, cats = official_functions(["normalize_category","calculate_metrics"]), official_categories()
    arms = trial.open_policy.ARMS
    metrics = {a:[] for a in arms};precision={a:0.0 for a in arms};act={a:Counter() for a in arms};details=[]
    for row in p["cases"]:
        case,lc=row["case"],row["reference_case"]
        original=originals[case]
        path=labels/(lc+".json")
        assert sha(path) == original["label_sha256"] == refs[lc]["sha256"] and trial.base.blob(path.read_bytes()) == refs[lc]["git_blob_sha"]
        truth=load(labels/norm["effective_relative_path"] if lc == norm["case"] else path)
        item=dict(case=case,label_pairs=original["label_pairs"],arms={"reference":original["arms"]["reference"]})
        gold={tuple(v) for v in original["label_pairs"]}
        for arm in arms:
            record=fixed[case][arm]
            assert record == json.loads(json.dumps(build(oldpred[case][arm],row,arm)))
            pred=record["prediction"]
            m=f["calculate_metrics"](truth,pred,cats)
            old=original["arms"][arm]
            pairs={(e["location"],f["normalize_category"](e["category"],cats)) for e in pred["errors"]}
            assert m["joint_accuracy"] == (len(pairs & gold)/len(gold) if gold else 0)
            pp=len(pairs & gold)/len(pairs) if pairs else 0
            precision[arm]+=pp; metrics[arm].append(m)
            recovered = pairs-{tuple(v) for v in old["pairs"]}
            act[arm].update(dict(rebound_fields=len(record["changes"]),more_accepted=len(recovered),
                                 recovered_hits=len(recovered & gold),new_false=len(recovered-gold),
                                 changed_cases=int(bool(recovered))))
            item["arms"][arm]=dict(joint=m["joint_accuracy"],location=m["location_accuracy"],pair_precision=pp,pairs=sorted(pairs))
            item["arms"][arm+"_strict"]=old
        details.append(item)
    scores={}
    for a in arms:
        official=aggregate(metrics[a])
        scores[a]={k:official[k] for k in ("location_category_joint","location_accuracy","weighted_category_f1")}
        scores[a]["pair_precision"]=precision[a]/len(details)
    paired={a+"_vs_"+a+"_strict":trial.compare(details,a,a+"_strict") for a in arms}
    paired["open_vs_reference"]=trial.compare(details,"open","reference")
    result=dict(n=len(details),scores=scores,activity={a:dict(v) for a,v in act.items()},paired=paired,
                per_case=details,new_model_calls=0,protocol_sha256=seal["protocol"],prediction_sha256=seal["predictions"],
                scorer_git_blob=SCORER_BLOB,scope=plan["exposure"])
    save(OUT/"SCORES.json",result)
    print(json.dumps({k:result[k] for k in ("scores","activity","new_model_calls")}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","score"))
    prepare() if parser.parse_args().phase=="prepare" else score()
