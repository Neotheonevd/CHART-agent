"""Open the benchmark annotations only after the prospective predictions have been sealed."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import claim_run as run
from portable_claims import compare_modes, passed
from seal_claims import save_once
from grade_indexed import aggregate, blob, mapped_pairs, official_categories, official_functions, reports, SCORER_BLOB


def paired_interval(values):
    matrix = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261119)
    ids = rng.integers(len(matrix),size=(10000,len(matrix)))
    limits = np.quantile(matrix[ids].mean(axis=1),[0.025,0.975],axis=0)
    return {"joint":limits[:,0].tolist(),"precision":limits[:,1].tolist()}


def grade():
    p = run.plan()
    freeze = run.load(run.OUT/"FROZEN.json")
    assert all(run.sha(run.OUT/name)==h for name,h in freeze.items())
    pred, act, ledger, idx = [run.load(run.OUT / f) for f in ("PREDICTIONS.json","ACTIVITY.json","RECEIPTS_HASHED.json","PUBLIC_INDEX.json")]
    label_dir = run.base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    acquired = run.load(label_dir/"ACQUISITION_COMPLETE.json")
    labels_by_id = {rec["case"]:rec for rec in acquired["files"]}
    patch = run.load(label_dir/"SYNTAX_NORMALIZATION.json")
    assert run.sha(label_dir/"SYNTAX_NORMALIZATION.json")==acquired["syntax_normalization_sha256"]
    changed = label_dir/patch["effective_relative_path"]
    assert run.sha(changed)==patch["effective_sha256"]
    categories = official_categories()
    scorer = official_functions(["normalize_category","calculate_metrics"])
    cases, raw_scores, sets, golds, effects = {}, {}, {}, {}, {}
    names = ["draft","peer",*run.claims.MODES,"both_decode_withdraw","both_decode_accuse","both_decode_anchor"]
    for row in p["cases"]:
        c,ref = row["case"],row["reference_case"]
        source = label_dir/(ref+".json")
        register = labels_by_id[ref]
        assert run.sha(source)==register["sha256"] and blob(source.read_bytes())==register["git_blob_sha"]
        label = run.load(changed if ref==patch["case"] else source)
        gold={(e["location"],scorer["normalize_category"](e["category"],categories)) for e in label["errors"]}
        golds[c]=gold
        desc, ev = run.util.raw_case(run.ab.old.DATA/"benchmarking/data/GAIA",row,idx)
        cases[c] = {"label":{"reference_case":ref,"label_blob":register["git_blob_sha"],"gold_pairs":sorted(gold)},
                    "scores":{"native":{},"mapped":{}}}
        for draw in run.DRAWS:
            for view in ("native","mapped"):
                cases[c]["scores"][view][draw] = {}
            for name in names:
                original = pred[c]["draft"] if name=="draft" else pred[c][draw][name]
                moved,_ = mapped_pairs(original,desc,ev)
                for view, coords in (("native",original),("mapped",moved)):
                    found = set(map(tuple,coords))
                    assert len(found)==len(coords)
                    prediction = reports(found)
                    official = scorer["calculate_metrics"](label,prediction,categories)
                    independent = run.RT.native_metrics(label,prediction)
                    assert official["joint_accuracy"]==independent["location_category_joint"]
                    assert official["location_accuracy"]==independent["location_accuracy"]
                    key=view,draw,c,name
                    sets[key]=found
                    raw_scores[key]=(official,independent)
                    cases[c]["scores"][view][draw][name]=dict(joint=official["joint_accuracy"],
                        precision=independent["pair_precision"],location=official["location_accuracy"],
                        tp=len(found&gold),fp=len(found-gold),fn=len(gold-found))
                if name=="draft":
                    continue
                stats = act[c][draw][name]
                t=effects.setdefault(draw,{}).setdefault(name,{"changed_cases":0,"decisions":Counter(),"classes":Counter(),"checks":Counter()})
                t["changed_cases"]+=int(set(map(tuple,original))!=set(map(tuple,pred[c]["draft"])))
                for edit in stats.get("actions",[]):
                    tag=edit["op"]+("_true" if tuple(edit["pair"]) in gold else "_false")
                    t["decisions"][tag]+=1
                    code=edit.get("finding",edit["relation"])
                    t["classes"][code+"_"+tag]+=1
                for component,reasons in stats.get("filters",{}).items():
                    for reason,n in reasons.items():
                        t["checks"][component+"_"+reason]+=n
    views = {"native":{},"mapped":{}}
    tables = {"all":list(cases),**p["folds"],"official_unpatched_116":[c for c,v in cases.items() if v["label"]["reference_case"]!=patch["case"]]}
    for view in views:
        for draw in run.DRAWS:
            output={}
            for fold,cohort in tables.items():
                summary={}
                for name in names:
                    metrics=[raw_scores[view,draw,c,name] for c in cohort]
                    official=aggregate([a for a,b in metrics])
                    independent=run.RT.summarize_native([b for a,b in metrics])
                    for key in ("location_category_joint","location_accuracy","weighted_category_f1"):
                        assert abs(official[key]-independent[key])<1e-12
                    s=[cases[c]["scores"][view][draw][name] for c in cohort]
                    summary[name]=dict(joint=float(official["location_category_joint"]), precision=float(independent["pair_precision"]),
                        location=float(official["location_accuracy"]), category_f1=float(official["weighted_category_f1"]),
                        **{k:sum(x[k] for x in s) for k in ("tp","fp","fn")})
                comparisons={}
                for label,(a,b) in compare_modes().items():
                    positive,negative,changed_pairs=[],[],Counter()
                    deltas=[]
                    for c in cohort:
                        scores=cases[c]["scores"][view][draw]
                        diff=[scores[a][k]-scores[b][k] for k in ("joint","precision")]
                        deltas.append(diff)
                        if diff[0]>0:
                            positive.append(c)
                        if diff[0]<0:
                            negative.append(c)
                        newer,older = sets[view,draw,c,a],sets[view,draw,c,b]
                        added,removed = newer-older,older-newer
                        changed_pairs.update(added_true=len(added&golds[c]),removed_true=len(removed&golds[c]),
                                             added_false=len(added-golds[c]),removed_false=len(removed-golds[c]))
                    comparisons[label] = dict(joint=summary[a]["joint"]-summary[b]["joint"],
                        precision=summary[a]["precision"]-summary[b]["precision"], wins=positive, losses=negative, **changed_pairs)
                    if fold in ("all","confirm") and label in ("both_vs_peer","both_vs_anchor"):
                        comparisons[label]["paired_95"]=paired_interval(deltas)
                interaction={k:summary["both"][k]-summary["withdraw"][k]-summary["accuse"][k]+summary["anchor"][k]
                             for k in ("joint","precision","tp","fp")}
                output[fold] = dict(n=len(cohort),cases=cohort,methods=summary,comparisons=comparisons,interaction=interaction)
            views[view][draw]=output
    pooled = {}
    for fold in ("all","confirm"):
        pooled[fold]={}
        for ref in ("peer","anchor"):
            values=[]
            for c in tables[fold]:
                by_draw=cases[c]["scores"]["native"]
                values.append([sum(by_draw[d]["both"][k]-by_draw[d][ref][k] for d in run.DRAWS)/len(run.DRAWS) for k in ("joint","precision")])
            pooled[fold][ref]=dict(joint=sum(v[0] for v in values)/len(values),precision=sum(v[1] for v in values)/len(values),
                                   paired_by_trace_95=paired_interval(values))
    score = dict(views=views,promotion=passed(views,run.DRAWS),paired_two_draws=pooled,activity=effects,categories=categories,
                 label_patch=patch,official_scorer_blob=SCORER_BLOB,protocol=freeze["PROTOCOL.json"],
                 sealed_predictions=freeze["PREDICTIONS.json"],known=ledger["known"],actual_cny=None)
    save_once("CASES.json",cases)
    save_once("SCORES.json",score)
    for d in run.DRAWS:
        for fold in ("all","confirm"):
            rows=views["native"][d][fold]["methods"]
            print(d,fold, {n:[round(100*rows[n]["joint"],3),round(100*rows[n]["precision"],3),rows[n]["fp"]] for n in run.ARMS},flush=True)
    print("Promotion",score["promotion"]["passed"],"usage",score["known"],flush=True)


if __name__=="__main__":
    grade()
