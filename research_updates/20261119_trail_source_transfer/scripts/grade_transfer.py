"""Grade the sealed source-transfer decisions using the official per-trace scorer."""
from collections import Counter

from experiment import ARMS, DRAWS, OUT, PARENT, RT, base, load, method, plan, save, sha
from grade_indexed import aggregate, blob, ci, compare, mapped_pairs, official_categories, official_functions, reports, SCORER_BLOB

MEASURES = ("location_category_joint","pair_precision","location_accuracy","weighted_category_f1")
CHALLENGERS = ("anchor_full","bare_open")
REFERENCES = ("peer","schema")


def progress_rule(results, candidate):
    checks = []
    for d in DRAWS:
        for fold in ("all","confirm"):
            scores = results["native"][d][fold]["scores"]
            for reference in REFERENCES:
                j = scores[candidate]["location_category_joint"] - scores[reference]["location_category_joint"]
                precision = scores[candidate]["pair_precision"] - scores[reference]["pair_precision"]
                checks.append(dict(draw=d,fold=fold,reference=reference,joint_delta=j,precision_delta=precision,passed=j>0 and precision>=0))
    return dict(passed=all(c["passed"] for c in checks),comparisons=checks)


def grade():
    p = plan()
    frozen = load(OUT/"FROZEN.json")
    assert all(sha(OUT/n)==h for n,h in frozen.items())
    predictions, index = load(OUT/"PREDICTIONS.json"), load(OUT/"PUBLIC_INDEX.json")
    activity, ledger = load(OUT/"ACTIVITY.json"), load(OUT/"RECEIPTS_HASHED.json")
    directory = base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    manifest = load(directory/"ACQUISITION_COMPLETE.json")
    pins = {r["case"]:r for r in manifest["files"]}
    patch = load(directory/"SYNTAX_NORMALIZATION.json")
    assert sha(directory/"SYNTAX_NORMALIZATION.json") == manifest["syntax_normalization_sha256"]
    repaired = directory/patch["effective_relative_path"]
    assert sha(repaired) == patch["effective_sha256"]
    categories, scorer = official_categories(), official_functions(["normalize_category","calculate_metrics"])
    modes = ["draft","peer","schema","bare_open","bare_full",*("anchor_"+v for v in method.VARIANTS)]
    contrasts = [(a,b) for a in CHALLENGERS for b in REFERENCES]
    contrasts.extend([("anchor_full", name) for name in ["draft","bare_full","bare_open",*("anchor_"+v for v in method.VARIANTS if v!="full")]])
    contrasts.extend([("anchor_open","bare_open"),("bare_full","bare_open"),("schema","peer")])
    truth, details, scored, changes = {}, {}, {}, {}
    for rr in p["cases"]:
        case, ref = rr["case"],rr["reference_case"]
        path = directory/(ref+".json")
        assert sha(path) == pins[ref]["sha256"] and blob(path.read_bytes()) == pins[ref]["git_blob_sha"]
        label = load(repaired if ref==patch["case"] else path)
        gold = {(x["location"],scorer["normalize_category"](x["category"],categories)) for x in label["errors"]}
        truth[case] = dict(reference_case=ref,label_blob=pins[ref]["git_blob_sha"],gold_pairs=sorted(gold))
        ev, desc = load(PARENT/rr["events"]),index["cases"][case]
        for d in DRAWS:
            for name in modes:
                native = predictions[case]["draft"] if name=="draft" else predictions[case][d][name]
                mapped, _ = mapped_pairs(native,desc,ev)
                for view, pairs in (("native",native),("mapped",mapped)):
                    coords = set(map(tuple,pairs))
                    assert len(coords)==len(pairs)
                    prediction = reports(coords)
                    official = scorer["calculate_metrics"](label,prediction,categories)
                    separate = RT.native_metrics(label,prediction)
                    assert official["joint_accuracy"] == separate["location_category_joint"]
                    assert official["location_accuracy"] == separate["location_accuracy"]
                    scored[view,d,case,name] = official,separate
                    details[view,d,case,name] = dict(joint=official["joint_accuracy"],pair_precision=separate["pair_precision"],pairs=sorted(coords),
                                                      tp=len(coords & gold),fp=len(coords-gold),fn=len(gold-coords))
                if name=="draft":
                    continue
                s = activity[case][d][name]
                tally = changes.setdefault(d,{}).setdefault(name,dict(accepted=Counter(),accepted_reasons=Counter(),vetoes=Counter(),parse_rejections=Counter(),changed_tasks=0))
                tally["changed_tasks"] += int(native!=predictions[case]["draft"])
                tally["vetoes"].update(s.get("vetoes",{}))
                tally["parse_rejections"].update(s.get("parse_rejections",{}))
                for a in s.get("accepted",[]):
                    tally["accepted"][a["op"]+("_hit" if tuple(a["pair"]) in gold else "_false")] += 1
                    tally["accepted_reasons"][a["relation"]] += 1
    views = {"native":{},"mapped":{}}
    for view in views:
        for d in DRAWS:
            tabs = {}
            subsets = {"all":list(truth),**p["folds"],"official_unpatched_116":[c for c in truth if truth[c]["reference_case"]!=patch["case"]]}
            subsets["complete_all_arms"] = [c for c in truth if all(activity[c][d][m]["status"]=="COMPLETE" for m in ("peer","schema","bare_full","anchor_full"))]
            for label, ids in subsets.items():
                if not ids:
                    continue
                rows = [dict(case=c,label_pairs=truth[c]["gold_pairs"],arms={m:details[view,d,c,m] for m in modes}) for c in ids]
                scores, pair_counts, comp = {},{},{}
                for m in modes:
                    selected = [scored[view,d,c,m] for c in ids]
                    official = aggregate([x[0] for x in selected])
                    native = RT.summarize_native([x[1] for x in selected])
                    scores[m] = {k:float(native[k]) for k in MEASURES}
                    assert all(abs(official[k]-native[k])<1e-12 for k in MEASURES if k!="pair_precision")
                    pair_counts[m] = {k:sum(r["arms"][m][k] for r in rows) for k in ("tp","fp","fn")}
                for a,b in contrasts:
                    delta = compare(rows,a,b)
                    delta["precision_delta"] = scores[a]["pair_precision"]-scores[b]["pair_precision"]
                    if (label in ("all","confirm") and a in CHALLENGERS and b in REFERENCES):
                        delta["paired_bootstrap_95"] = ci(rows,a,b)
                    assert delta["added_hits"]-delta["removed_hits"] == pair_counts[a]["tp"]-pair_counts[b]["tp"]
                    assert delta["added_false"]-delta["removed_false"] == pair_counts[a]["fp"]-pair_counts[b]["fp"]
                    comp[a+"_minus_"+b] = delta
                tabs[label] = dict(n=len(ids),scores=scores,counts=pair_counts,contrasts=comp)
            views[view][d] = tabs
    save(OUT/"CASES.json",truth)
    stability = {m:sum(predictions[c]["C"][m]==predictions[c]["D"][m] for c in truth) for m in modes if m!="draft"}
    statuses = Counter(rec["status"] for regs in ledger["draws"].values() for rec in regs.values())
    summary = dict(views=views,promotion={m:progress_rule(views,m) for m in CHALLENGERS},activity=changes,same_pairs_between_draws=stability,
                   known=ledger["known"],physical_status=statuses,actual_cny=None,
                   unreported_reserve=sum(v["unreported_reserve"] for regs in ledger["draws"].values() for v in regs.values()),
                   canonical_categories=categories,malformed_label=patch,scorer_git_blob=SCORER_BLOB,coordinates_sha256=sha(OUT/"CASES.json"),
                   predictions_sha256=frozen["PREDICTIONS.json"],protocol_sha256=frozen["PROTOCOL.json"])
    save(OUT/"SCORES.json",summary)
    for view, draws in views.items():
        for d, sets in draws.items():
            for g in ("all","confirm"):
                print(view,d,g,{m:[round(100*sets[g]["scores"][m][k],3) for k in MEASURES[:2]] for m in ("peer","schema","bare_open","bare_full","anchor_full")})
    print("promotion",{m:s["passed"] for m,s in summary["promotion"].items()},"physical",dict(statuses),ledger["known"],flush=True)


if __name__ == "__main__":
    grade()
