"""Post-seal official metrics, paired edits and a fixed-nomination diagnostic ceiling."""

import argparse
from collections import Counter
import json
import math
import socket
from unittest.mock import patch

from run_trial import ORIGINAL, PARENT, RESEARCH, RT, RUNS, blob, load, policy, receipt, reconstruct, save, sha, verify
from common import official_categories, official_functions, SCORER_BLOB
from score_reference import aggregate


def compare(rows, left, right):
    counts = Counter()
    wins, losses = [], []
    for row in rows:
        a, b = row["arms"][left], row["arms"][right]
        if a["joint"] > b["joint"]:
            wins.append(row["case"])
        elif a["joint"] < b["joint"]:
            losses.append(row["case"])
        old = {tuple(v) for v in b["pairs"]}
        new = {tuple(v) for v in a["pairs"]}
        gold = {tuple(v) for v in row["label_pairs"]}
        counts.update(dict(added_hits=len((new-old) & gold), removed_hits=len((old-new) & gold),
                           added_false=len((new-old)-gold), removed_false=len((old-new)-gold),
                           changed_tasks=int(old != new)))
    n = len(wins) + len(losses)
    p = min(1, 2*sum(math.comb(n, i) for i in range(min(len(wins),len(losses))+1))/2**n)
    return dict(**counts,wins=wins,losses=losses,ties=len(rows)-n,descriptive_sign_p=p,
                joint_delta=sum(r["arms"][left]["joint"]-r["arms"][right]["joint"] for r in rows)/len(rows))


def actual_usage(out, p):
    rows, tokens, models = [], Counter(), Counter()
    expected = {v["hash"] for case in p["cases"] for v in case["requests"].values()}
    assert {folder.name for folder in (out/"network").iterdir()} == expected
    for h in sorted(expected):
        rec,_ = receipt(out,h)
        assert not rec.get("budget_overrun")
        values = {k:rec["usage"][k] for k in ("total_tokens","prompt_tokens","completion_tokens",
                                                 "prompt_cache_hit_tokens","prompt_cache_miss_tokens")}
        assert values["prompt_tokens"]+values["completion_tokens"] == values["total_tokens"]
        tokens.update(values)
        models[rec["response_model"]] += 1
        rows.append(dict(request=h,response=rec["response_sha256"],response_id_sha256=policy.digest(rec["response_id"].encode()),
                         model=rec["response_model"],usage=values,status=rec["status"]))
    assert len({r["response_id_sha256"] for r in rows}) == len(expected) == p["actual_new_requests"]
    return dict(calls=len(expected),tokens=dict(tokens),models=dict(models),actual_cost_cny=None,receipts=rows)


def score(out):
    p = verify(out)
    frozen = load(out/"PREDICTIONS_FROZEN.json")
    assert sha(out/"PREDICTIONS.json") == frozen["predictions"] and sha(out/"PROTOCOL.json") == frozen["protocol"]
    pred = load(out/"PREDICTIONS.json")
    for row in p["cases"]:
        assert pred[row["case"]] == reconstruct(out,row)
    labels = RESEARCH/"runs/trail_official_raw_full148_merged_20261116_01/scoring_labels"
    acquisition = load(labels/"ACQUISITION_COMPLETE.json")
    normal = load(labels/"SYNTAX_NORMALIZATION.json")
    assert sha(labels/"SYNTAX_NORMALIZATION.json") == acquisition["syntax_normalization_sha256"]
    original = (labels/(normal["case"]+".json")).read_bytes()
    effective = (labels/normal["effective_relative_path"]).read_bytes()
    at = normal["deleted_byte_index"]
    assert original[at:at+1] == b"," and original[:at]+original[at+1:] == effective
    assert sha(labels/normal["effective_relative_path"]) == normal["effective_sha256"]
    refs = {r["case"]:r for r in acquisition["files"]}
    funcs = official_functions(["normalize_category","calculate_metrics"])
    categories = official_categories()
    names = ("reference","collaborator","floor",*policy.MODES)
    totals = {name:[] for name in names}
    native = {name:[] for name in names}
    detail, ceiling = [], Counter()
    costs = {mode:Counter() for mode in policy.MODES}
    for row in p["cases"]:
        case, lc = row["case"], row["reference_case"]
        file = labels/(lc+".json")
        assert sha(file) == refs[lc]["sha256"] and blob(file.read_bytes()) == refs[lc]["git_blob_sha"]
        truth = load(labels/normal["effective_relative_path"] if lc == normal["case"] else file)
        base = load(out/"inputs"/(case+".json"))
        gold_cats = [funcs["normalize_category"](e["category"],categories) for e in truth["errors"] if e.get("category")]
        gold = set(zip((e.get("location","") for e in truth["errors"]),gold_cats))
        item = dict(case=case,eligible=row["eligible"],operation=row["operation"],terminal_visible=row["terminal_visible"],
                    label_sha256=refs[lc]["sha256"],label_pairs=sorted(gold),arms={})
        for name in names:
            output = base[name] if name not in policy.MODES else pred[case][name]["prediction"]
            metric = funcs["calculate_metrics"](truth,output,categories)
            independent = RT.native_metrics(truth,output)
            assert independent["location_category_joint"] == metric["joint_accuracy"]
            assert independent["location_accuracy"] == metric["location_accuracy"]
            totals[name].append(metric)
            native[name].append(independent)
            pairs = {(e["location"],funcs["normalize_category"](e["category"],categories)) for e in output["errors"]}
            item["arms"][name] = dict(joint=metric["joint_accuracy"],location=metric["location_accuracy"],
                                      pair_precision=independent["pair_precision"],pairs=sorted(pairs))
            if name in policy.MODES:
                record = pred[case][name]
                costs[name].update(dict(calls=record["calls"],tokens=record["tokens"]))
                item["arms"][name].update(decision=record["decision"],final_request=record["final_request"])
        if row["eligible"]:
            ctx = base["context"]
            a = (ctx["original"]["location"],ctx["original"]["category"])
            b = (ctx["rival"]["location"],ctx["rival"]["category"])
            baseline = {tuple(v) for v in item["arms"]["floor"]["pairs"]}
            choices = {"keep":baseline,"replace":baseline-{a}|{b},"both":baseline|{b}}
            cf = {k:len(v & gold)/len(gold) if gold else 0 for k,v in choices.items()}
            item["registered_pair"] = dict(incumbent=a,rival=b,incumbent_correct=a in gold,rival_correct=b in gold,
                                           attainable_joint=cf)
            ceiling[f"incumbent{int(a in gold)}_rival{int(b in gold)}"] += 1
            for mode in policy.MODES:
                actual = item["arms"][mode]
                assert actual["joint"] == cf[actual["decision"]["action"]]
            item["best_attainable"] = max(cf.values())
        else:
            item["best_attainable"] = item["arms"]["reference"]["joint"]
        detail.append(item)
    summary = {}
    for name in names:
        official = aggregate(totals[name])
        independent = RT.summarize_native(native[name])
        for k in ("location_category_joint","location_accuracy","weighted_category_f1"):
            assert abs(official[k]-independent[k]) < 1e-12
        summary[name] = {k:official[k] for k in ("location_category_joint","location_accuracy","weighted_category_f1")}
        summary[name]["pair_precision"] = independent["pair_precision"]
    paired = {f"full_vs_{k}":compare(detail,"full",k) for k in names if k != "full"}
    paired.update({f"{k}_vs_reference":compare(detail,k,"reference") for k in policy.MODES if k != "full"})
    primary = paired["full_vs_reference"]
    expand = (primary["joint_delta"] > 1e-12 and primary["removed_hits"] == 0
              and all(summary["full"][k]+1e-12 >= summary["reference"][k] for k in ("weighted_category_f1","pair_precision"))
              and all(paired[f"full_vs_{k}"]["joint_delta"] >= -1e-12 for k in policy.MODES if k != "full"))
    usage = actual_usage(out,p)
    result = dict(n=p["n"],fold=p["fold"],scores=summary,paired=paired,expand=expand,
        eligible=sum(r["eligible"] for r in detail),distinct_outcome_available=sum(r["terminal_visible"] for r in detail),
        fixed_nomination_diagnostic=dict(breakdown=dict(ceiling),best_possible_macro_joint=sum(r["best_attainable"] for r in detail)/len(detail),
            scope="After-seal ceiling within the fixed keep/replace/both action space. Not an achievable model score."),
        physical={k:v for k,v in usage.items() if k!="receipts"},logical={k:dict(v) for k,v in costs.items()},
        protocol_sha256=frozen["protocol"],predictions_sha256=frozen["predictions"],scorer_git_blob=SCORER_BLOB,
        per_case=detail,scope=p["exposure"])
    save(out/"RECEIPTS.json",usage["receipts"])
    save(out/"SCORES.json",result)
    print(json.dumps({k:result[k] for k in ("n","eligible","distinct_outcome_available","scores","expand","physical","fixed_nomination_diagnostic")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=RUNS, default="pilot")
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline scoring")):
        score(RUNS[parser.parse_args().fold])
