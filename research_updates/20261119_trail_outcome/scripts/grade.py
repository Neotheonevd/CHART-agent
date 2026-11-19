"""Score sealed predictions using both TRAIL implementations; release coordinates only."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

import trial
from trial import OUT, PARENT, ORIGINAL, RT, base, blob, load, save, sha, verdict
from common import official_categories, official_functions, SCORER_BLOB
from score_reference import aggregate
from score import compare


def intervals(rows, a, b):
    delta = np.array([[r["arms"][a][metric] - r["arms"][b][metric] for metric in ("joint", "pair_precision")] for r in rows])
    rng = np.random.default_rng(20261119)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    bounds = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975], axis=0)
    return {m: [float(x) for x in bounds[:, i]] for i, m in enumerate(("joint", "pair_precision"))}


def main():
    protocol = trial.protocol()
    freeze = load(OUT / "FROZEN.json")
    assert all(sha(OUT / k) == v for k, v in freeze.items())
    proposed = load(OUT / "PREDICTIONS.json")
    activity = load(OUT / "ACTIVITY.json")
    receipt = load(OUT / "RECEIPTS_HASHED.json")
    parent, other = load(PARENT / "PREDICTIONS.json"), load(ORIGINAL / "PREDICTIONS.json")
    cats = official_categories()
    funcs = official_functions(["normalize_category", "calculate_metrics"])
    label_dir = base.RESEARCH / "runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    manifest = load(label_dir / "ACQUISITION_COMPLETE.json")
    source = {r["case"]: r for r in manifest["files"]}
    patch = load(label_dir / "SYNTAX_NORMALIZATION.json")
    assert sha(label_dir / "SYNTAX_NORMALIZATION.json") == manifest["syntax_normalization_sha256"]
    assert sha(label_dir / patch["effective_relative_path"]) == patch["effective_sha256"]
    official, native, coords = {}, {}, []
    methods = ("collaborator", "schema_fixed", "draft", *verdict.ARMS)
    for row in protocol["cases"]:
        case, ref = row["case"], row["reference_case"]
        path = label_dir / (ref + ".json")
        assert sha(path) == source[ref]["sha256"] and blob(path.read_bytes()) == source[ref]["git_blob_sha"]
        gold = load(label_dir / patch["effective_relative_path"] if ref == patch["case"] else path)
        variants = dict(collaborator=other[case]["full"]["prediction"], schema_fixed=parent[case]["full"]["prediction"],
                        draft=parent[case]["local_floor"]["prediction"], **proposed[case])
        def pairs(report):
            return sorted({(r["location"], funcs["normalize_category"](r["category"], cats)) for r in report["errors"]})
        official[case], native[case], arms = {}, {}, {}
        for mode in methods:
            pred = variants[mode]
            off = funcs["calculate_metrics"](gold, pred, cats)
            alt = RT.native_metrics(gold, pred)
            assert off["joint_accuracy"] == alt["location_category_joint"] and off["location_accuracy"] == alt["location_accuracy"]
            official[case][mode], native[case][mode] = off, alt
            arms[mode] = dict(joint=off["joint_accuracy"], pair_precision=alt["pair_precision"], pairs=pairs(pred))
        coords.append(dict(case=case, reference_case=ref, label_git_blob=source[ref]["git_blob_sha"], label_pairs=pairs(gold), arms=arms))
    ids = [r["case"] for r in coords]
    assert len(ids) == len(set(ids)) == 117
    complete = [c for c in ids if all(activity[c][m]["status"] == "COMPLETE" for m in verdict.ARMS)]
    native_cli_cases = [r["case"] for r in coords if r["reference_case"] != patch["case"]]
    assert len(native_cli_cases) == 116
    folds = {"all": ids, **protocol["folds"], "four_calls_complete": complete, "official_unpatched_116": native_cli_cases}
    by_case = {r["case"]: r for r in coords}
    metrics = ("location_category_joint", "pair_precision", "weighted_category_f1", "location_accuracy")
    contrasts = [("schema_fixed", "collaborator"), ("full", "collaborator"), ("full", "schema_fixed"), ("full", "draft")]
    contrasts += [("full", other_mode) for other_mode in verdict.ARMS if other_mode != "full"]
    groups = {}
    for fold, subset in folds.items():
        if not subset:
            continue
        values, paired = {}, {}
        rows = [by_case[c] for c in subset]
        for mode in methods:
            a = aggregate([official[c][mode] for c in subset])
            b = RT.summarize_native([native[c][mode] for c in subset])
            assert all(abs(a[m] - b[m]) < 1e-12 for m in metrics if m != "pair_precision")
            values[mode] = {m: float(b[m]) for m in metrics}
        for a, b in contrasts:
            counts = compare(rows, a, b)
            counts["precision_delta"] = values[a]["pair_precision"] - values[b]["pair_precision"]
            counts["paired_bootstrap_95"] = intervals(rows, a, b)
            paired[a + "_minus_" + b] = counts
        groups[fold] = dict(n=len(subset), scores=values, contrasts=paired)
    action_breakdown = {}
    changes_by_cat = {}
    for mode in verdict.ARMS:
        totals, categories, rejected = Counter(), {}, Counter()
        for r in coords:
            case = r["case"]
            record = activity[case][mode]
            truth = {tuple(v) for v in r["label_pairs"]}
            rejected.update(record["rejected"])
            for a in record["accepted"]:
                tag = a["op"] + ("_hit" if tuple(a["pair"]) in truth else "_false")
                totals[tag] += 1
                categories.setdefault(a["pair"][1], Counter())[tag] += 1
        action_breakdown[mode] = dict(cases_with_edits=sum(bool(activity[c][mode]["accepted"]) for c in ids), counts=dict(totals), rejected=dict(rejected))
        changes_by_cat[mode] = categories
    usage, statuses, finishes, fps, returned_models = Counter(), Counter(), Counter(), Counter(), Counter()
    for h, item in receipt.items():
        rec, _ = trial.snapshot(h)
        statuses[rec["status"]] += 1
        if rec["status"] == "COMPLETE":
            for k in ("total_tokens", "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                usage[k] += rec["usage"].get(k, 0)
            finishes[rec.get("finish_reason")] += 1
            fps[rec.get("system_fingerprint")] += 1
            returned_models[rec.get("response_model")] += 1
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] == sum(v["tokens"] for v in receipt.values())
    primary = {fold: groups[fold]["contrasts"]["full_minus_schema_fixed"] for fold in ("all", "confirm")}
    passes = all(v["joint_delta"] > 0 and v["precision_delta"] >= 0 for v in primary.values())
    logical = {mode: dict(calls=len(ids)*7, tokens_known=sum(activity[c][mode]["logical_tokens"] for c in ids),
                          unknown_reserved=sum(activity[c][mode]["unknown_reserve"] for c in ids)) for mode in verdict.ARMS}
    logical.update({name: dict(calls=sum(v["full"]["logical_calls"] for v in src.values()), tokens_known=sum(v["full"]["tokens"] for v in src.values()))
                    for name, src in (("schema_fixed", parent), ("collaborator", other))})
    endpoint_roles = Counter(k for r in protocol["cases"] for k in r["endpoint_fields"])
    result = dict(experiment="TRAIL-GAIA outcome adjudication", scorer_git_blob=SCORER_BLOB,
                  protocol_sha256=freeze["PROTOCOL.json"], predictions_sha256=freeze["PREDICTIONS.json"], groups=groups,
                  advance_under_frozen_rule=passes, conditional_six_call_prefix=True,
                  original_cli_sensitivity=dict(skipped=patch["case"], reason="Official JSON contains one trailing comma. Native CLI skips the unparseable label. Full117 uses the prior syntax-only normalization.",
                                                source_sha256=patch["original_sha256"], effective_sha256=patch["effective_sha256"], deleted_byte=patch["deleted_byte_index"]),
                  official_categories=cats, coverage=dict(zero_gold_pairs=sum(not r["label_pairs"] for r in coords), all_spans=sum(r["nodes"] for r in protocol["cases"]), local_visible=sum(r["nodes_with_local_observation"] for r in protocol["cases"]),
                                traces_with_endpoint_role=dict(endpoint_roles)), action_breakdown=action_breakdown, actions_by_category=changes_by_cat,
                  usage=dict(physical_slots=len(receipt), status=dict(statuses), usage=dict(usage), models=dict(returned_models),
                             fingerprints=dict(fps), finish_reasons=dict(finishes), prefix_calls_per_arm=len(ids)*6,
                             single_shared_prefix_tokens=sum(r["prefix_tokens"] for r in protocol["cases"]),
                             reserved_unreported=sum(v["reserved_if_unreported"] for v in receipt.values()), logical=logical, actual_cost_cny=None),
                  interval="Paired trace-level percentile bootstrap, 10,000 resamples, seed 20261119. It reflects case variability conditional on this fixed set of responses. Repeatedly studied public data, no new-task validation.")
    save(OUT / "CASES.json", coords)
    result["coordinates_sha256"] = sha(OUT / "CASES.json")
    save(OUT / "SCORES.json", result)
    for fold in ("all", "confirm"):
        print(fold, json.dumps({m: [round(v["location_category_joint"]*100, 4), round(v["pair_precision"]*100, 4)] for m, v in groups[fold]["scores"].items()}))
    print("advance", passes, "physical", dict(statuses), dict(usage))


if __name__ == "__main__":
    main()
