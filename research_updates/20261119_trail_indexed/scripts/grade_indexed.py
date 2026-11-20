"""Post-seal official GAIA grading under native and published span conventions."""
from collections import Counter
import json

import numpy as np

import run_indexed as run
from run_indexed import ARMS, DRAWS, OUT, PARENT, RT, VARIANTS, load, save, sha
from location_protocol import mapped_pairs
from common import official_categories, official_functions, SCORER_BLOB, blob
from score_reference import aggregate
from score import compare


def reports(pairs):
    return {"errors": [{"location": l, "category": c} for l, c in pairs]}


def ci(rows, left, right):
    diff = np.array([[r["arms"][left][m]-r["arms"][right][m] for m in ("joint", "pair_precision")] for r in rows])
    index = np.random.default_rng(20261119).integers(len(rows), size=(10000, len(rows)))
    endpoints = np.quantile(diff[index].mean(axis=1), [0.025, 0.975], axis=0)
    return {m: list(map(float, endpoints[:, i])) for i, m in enumerate(("joint", "pair_precision"))}


def main():
    p = run.plan()
    freeze = load(OUT / "FROZEN.json")
    for n, h in freeze.items():
        assert sha(OUT/n) == h
    pred = load(OUT/"PREDICTIONS.json")
    idx = load(OUT/"PUBLIC_INDEX.json")
    activity = load(OUT/"ACTIVITY.json")
    receipt = load(OUT/"RECEIPTS_HASHED.json")
    parent = run.base.RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01"
    labels = parent/"scoring_labels"
    mf = load(labels/"ACQUISITION_COMPLETE.json")
    sources = {r["case"]: r for r in mf["files"]}
    patch = load(labels/"SYNTAX_NORMALIZATION.json")
    assert sha(labels/"SYNTAX_NORMALIZATION.json") == mf["syntax_normalization_sha256"]
    effective = labels/patch["effective_relative_path"]
    assert sha(effective) == patch["effective_sha256"]
    categories, f = official_categories(), official_functions(["normalize_category", "calculate_metrics"])
    modes = [*ARMS, *("indexed_"+v for v in VARIANTS), "draft", "peer_archive", "schema_archive", "old_full_archive"]
    contrasts = [("indexed", name) for name in ("peer", "schema", "old_full", "indexed_no_endpoint", "indexed_local", "draft", "schema_archive", *["indexed_"+v for v in VARIANTS])]
    contrasts += [("old_full", "old_no_endpoint"), ("schema", "peer"), ("indexed_no_drop", "schema"), ("indexed_specialist_agreement", "schema")]
    views = ("native", "mapped")
    raw_metrics = {v: {d: {} for d in DRAWS} for v in views}
    cases, coordinate_arrays, moves, bookkeeping = {}, {}, {}, {}
    for row in p["cases"]:
        case, ref = row["case"], row["reference_case"]
        path = labels/(ref+".json")
        assert sha(path) == sources[ref]["sha256"] and blob(path.read_bytes()) == sources[ref]["git_blob_sha"]
        gold = load(effective if ref == patch["case"] else path)
        truth = sorted({(e["location"], f["normalize_category"](e["category"], categories)) for e in gold["errors"]})
        cases[case] = dict(reference_case=ref, gold_pairs=truth, label_blob=sources[ref]["git_blob_sha"])
        events = load(PARENT/row["events"])
        desc = idx["cases"][case]
        for draw in DRAWS:
            for view in views:
                raw_metrics[view][draw][case] = {}
            pairs_for_arm = {**pred[case]["archives"], **pred[case][draw]}
            for mode in modes:
                native = pairs_for_arm[mode]
                projected, changes = mapped_pairs(native, desc, events)
                m = moves.setdefault(draw, {}).setdefault(mode, Counter())
                m.update(dict(transferred_pairs=len(changes), changed_input_traces=int(bool(changes)),
                              changed_pair_sets=int(set(map(tuple,native)) != set(projected)), collapsed=len(native)-len(projected)))
                for view, pairs in (("native", native), ("mapped", projected)):
                    pair_list = list(map(tuple, pairs))
                    prediction = reports(pair_list)
                    official = f["calculate_metrics"](gold, prediction, categories)
                    independent = RT.native_metrics(gold, prediction)
                    assert official["joint_accuracy"] == independent["location_category_joint"] and official["location_accuracy"] == independent["location_accuracy"]
                    assert len(set(pair_list)) == independent["predicted_pairs"]
                    raw_metrics[view][draw][case][mode] = (official, independent)
                    coordinate_arrays[(view, draw, case, mode)] = dict(joint=official["joint_accuracy"], pair_precision=independent["pair_precision"], pairs=pair_list)
                if mode not in activity[case][draw]:
                    continue
                info = activity[case][draw][mode]
                b = bookkeeping.setdefault(draw, {}).setdefault(mode, {"calls": 0, "logical_known_tokens": 0, "reserved": 0, "statuses": Counter(),
                                                                    "edits": Counter(), "reasons": Counter(), "rejections": Counter(), "changed_traces": 0})
                b["calls"] += 7
                b["logical_known_tokens"] += info["logical_known_tokens"]
                b["reserved"] += info["unreported_reserve"]
                b["statuses"][info["status"]] += 1
                b["changed_traces"] += int(set(map(tuple, native)) != set(map(tuple, pred[case]["archives"]["draft"])))
                b["rejections"].update(info.get("rejected", {}))
                for a in info.get("accepted", []):
                    tag = a["op"] + ("_hit" if tuple(a["pair"]) in truth else "_false")
                    b["edits"][tag] += 1
                    b["reasons"][a.get("relation", "legacy")] += 1
    result = {v: {} for v in views}
    ids = list(cases)
    sensitivity = [c for c in ids if cases[c]["reference_case"] != patch["case"]]
    folds = {"all": ids, **p["folds"], "official_unpatched_116": sensitivity}
    measures = ("location_category_joint", "pair_precision", "location_accuracy", "weighted_category_f1")
    for view in views:
        for draw in DRAWS:
            complete = [c for c in ids if all(activity[c][draw][m]["status"] == "COMPLETE" for m in ARMS)]
            groups = {}
            for name, selected in {**folds, "seven_complete": complete}.items():
                if not selected:
                    continue
                rows = [dict(case=c, label_pairs=cases[c]["gold_pairs"], arms={m: coordinate_arrays[(view,draw,c,m)] for m in modes}) for c in selected]
                scores, contrasted = {}, {}
                for mode in modes:
                    items = [raw_metrics[view][draw][c][mode] for c in selected]
                    official = aggregate([x[0] for x in items]); native = RT.summarize_native([x[1] for x in items])
                    assert all(abs(official[m] - native[m]) < 1e-12 for m in measures if m != "pair_precision")
                    scores[mode] = {m: float(native[m]) for m in measures}
                    if view == "mapped":
                        assert abs(result["native"][draw][name]["scores"][mode]["weighted_category_f1"] - scores[mode]["weighted_category_f1"]) < 1e-12
                for a, b in contrasts:
                    tab = compare(rows, a, b)
                    tab["precision_delta"] = scores[a]["pair_precision"] - scores[b]["pair_precision"]
                    if name in ("all", "confirm") and (a, b) in (("indexed", "schema"), ("indexed", "indexed_no_endpoint"), ("indexed", "indexed_local"), ("old_full", "old_no_endpoint")):
                        tab["paired_bootstrap_95"] = ci(rows, a, b)
                    contrasted[a+"_minus_"+b] = tab
                groups[name] = dict(n=len(selected), scores=scores, contrasts=contrasted)
            result[view][draw] = groups
    promotion = all(result["native"][d][g]["contrasts"]["indexed_minus_schema"]["joint_delta"] > 0 and
                    result["native"][d][g]["contrasts"]["indexed_minus_schema"]["precision_delta"] >= 0 for d in DRAWS for g in ("all", "confirm"))
    stability = {}
    for mode in ARMS:
        hashes = {r["case"]: r["requests"][mode]["hash"] for r in p["cases"]}
        stability[mode] = dict(same_pairs=sum(pred[c]["A"][mode] == pred[c]["B"][mode] for c in ids),
            same_parsed_answer=sum(receipt["draws"]["A"][h]["parsed_digest"] is not None and receipt["draws"]["A"][h]["parsed_digest"] == receipt["draws"]["B"][h]["parsed_digest"] for h in hashes.values()),
            complete_both=sum(all(receipt["draws"][d][h]["status"] == "COMPLETE" for d in DRAWS) for h in hashes.values()))
    historical = load(parent/"INDEPENDENT_AUDIT.json")
    assert historical["passed"] and historical["all_inputs_and_original_prompt_exact"]
    published_reference = load(parent/"SCORES.json")["scores"]["GAIA"]
    save(OUT/"CASES.json", cases)
    summary = dict(views=result, primary_advance=promotion, actions=bookkeeping, normalization_moves=moves, draw_stability=stability,
        known=receipt["known"], physical_status=dict(Counter(x["status"] for v in receipt["draws"].values() for x in v.values())),
        unreported_reserve=sum(x["unreported_reserve"] for v in receipt["draws"].values() for x in v.values()), actual_cny=None,
        protocol_sha256=freeze["PROTOCOL.json"], predictions_sha256=freeze["PREDICTIONS.json"], coordinates_sha256=sha(OUT/"CASES.json"),
        canonical_categories=categories, scorer_git_blob=SCORER_BLOB, malformed_label=patch,
        historical_one_call=dict(arm="Official full raw TRAIL prompt on DeepSeek Flash, separate prior run with a different input budget", n=published_reference["all_scheduled"]["n"],
            parsed=published_reference["valid"], macro_joint=published_reference["all_scheduled"]["location_category_joint"],
            parsed_only_joint=published_reference["parsed_only"]["location_category_joint"], source_audit=sha(parent/"INDEPENDENT_AUDIT.json")))
    save(OUT/"SCORES.json", summary)
    for view in views:
        for d in DRAWS:
            for fold in ("all", "confirm"):
                print(view, d, fold, json.dumps({m:[round(100*s["location_category_joint"],3),round(100*s["pair_precision"],3)]
                    for m,s in result[view][d][fold]["scores"].items() if m in ARMS or m in ("indexed_no_drop", "indexed_specialist_agreement")}))
    print("advance", promotion, summary["physical_status"], summary["known"], flush=True)


if __name__ == "__main__":
    main()
