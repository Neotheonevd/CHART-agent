"""Regrade sealed public coordinates with both upstream evaluators and audit resource use."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import external as study


def analysis_basis():
    path = HERE / "paired_basis.py"
    if not path.exists():
        path = HERE.parent / "who_unexplained_20261119/verify.py"
    spec = importlib.util.spec_from_file_location("who_family_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_sources(kit, dataset, protocol, requests):
    cohort = study.read(kit / "inputs/cohort.json")
    assert study.checksum((kit / "inputs/cohort.json").read_bytes()) == protocol["cohort"]
    originals = study.read(kit / "inputs/public.json")
    masked = {case: dict(public, reference_task_answer="") for case, public in originals.items()}
    assert study.checksum(study.canonical(masked)) == protocol["public"]
    labels = study.read(kit / "scoring/labels.json")
    families, bundles = {}, {}
    for row in cohort:
        case = row["case"]
        raw = (dataset / row["group"] / row["filename"]).read_bytes()
        source = json.loads(raw)
        gold = labels[case]
        assert study.checksum(raw) == gold["source_sha256"]
        assert (source["mistake_agent"], str(source["mistake_step"])) == (gold["mistake_agent"], gold["mistake_step"])
        families[case] = study.checksum(("Who&When question_ID " + source["question_ID"]).encode())
        bundles[case] = study.make_bundle(row, source, keep_scoring_metadata=True)
        public = masked[case]
        for method in ("atap", "corex"):
            original = study.messages(method, row, public, source if method == "atap" else None)
            assert study.checksum(study.canonical(original)) == requests[case][method]["request"]
            assert study.reserve(original) == requests[case][method]["reserve"]
        assert study.messages("atap", row, public) == study.messages("atap", row, public, source)
    assert len(families) == 184 and len(set(families.values())) == 139
    return cohort, families, bundles


def grade_native(bundles, decisions):
    from atap.compare import evaluate_against_gt
    algorithm = study.lib.create("attribute", "all_at_once")
    for case, bundle in bundles.items():
        decision = decisions[case]
        hypotheses = [] if decision is None else [study.lib.Hypothesis(**decision, root_cause="")]
        algorithm.emit(bundle, hypotheses)
    scored = evaluate_against_gt(list(bundles.values()))
    assert scored["n_failed"] == len(bundles)
    result = {}
    for case, bundle in bundles.items():
        record = scored["per_fault"][bundle.trace_id]
        decision = decisions[case] or {}
        assert (record["pred_agent"], record["pred_step"]) == (decision.get("agent"), decision.get("step"))
        result[case] = dict(agent=record["hit_agent"], step=record["hit_step"],
                            joint=record["hit_agent"] and record["hit_step"])
    return result


def audit_charges(predictions, requests, cohort):
    receipt_ids, responses = set(), set()
    cells = {}
    expected_fields = {"case", "ordinal", "request", "response", "reserve", "response_id_sha256", "usage",
                       "fingerprint", "finish"}
    for cell, entries in predictions.items():
        method = cell.split("_")[1]
        assert [r["case"] for r in entries] == [r["case"] for r in cohort]
        totals, finish_counts, fingerprints = Counter(), Counter(), Counter()
        for row, entry in zip(cohort, entries):
            case = row["case"]
            assert entry["group"] == row["group"] and entry["phase"] == row["phase"]
            assert set(entry) == {"case", "primary", "native", "group", "phase", "charges"}
            charges = entry["charges"]
            assert 1 <= len(charges) <= (3 if method == "atap" else 1)
            if len(charges) == 1:
                assert entry["primary"] == entry["native"]
            else:
                assert entry["primary"] is None
            for decision in (entry["primary"], entry["native"]):
                assert decision is None or (set(decision) == {"agent", "step"} and type(decision["step"]) is int
                                            and isinstance(decision["agent"], str))
            totals["trajectories"] += 1
            totals["primary_missing"] += entry["primary"] is None
            totals["native_missing"] += entry["native"] is None
            totals["format_repair_calls"] += len(charges) - 1
            totals["format_repair_cases"] += len(charges) > 1
            for ordinal, charge in enumerate(charges):
                assert set(charge) == expected_fields and (charge["case"], charge["ordinal"]) == (case, ordinal)
                for name in ("request", "response", "response_id_sha256"):
                    assert len(charge[name]) == 64 and int(charge[name], 16) >= 0
                assert charge["response_id_sha256"] not in receipt_ids and charge["response"] not in responses
                receipt_ids.add(charge["response_id_sha256"])
                responses.add(charge["response"])
                if ordinal == 0:
                    assert requests[case][method] == {"request": charge["request"], "reserve": charge["reserve"]}
                    assert charge["reserve"] <= requests[case]["shared_first_call_ceiling"]
                usage = charge["usage"]
                assert usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"] <= charge["reserve"]
                assert usage["completion_tokens"] <= study.MAXIMUM
                if "prompt_cache_hit_tokens" in usage and "prompt_cache_miss_tokens" in usage:
                    assert usage["prompt_cache_hit_tokens"] + usage["prompt_cache_miss_tokens"] == usage["prompt_tokens"]
                for key in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                    if key in usage:
                        totals[key] += usage[key]
                        if ordinal == 0:
                            totals["first_" + key] += usage[key]
                totals["calls"] += 1
                fingerprints[charge["fingerprint"] or "unreported"] += 1
                finish_counts[charge["finish"]] += 1
        cells[cell] = dict(totals=totals, fingerprint=fingerprints, finish=finish_counts)
    return dict(cells=cells, physical_replies=len(receipt_ids), actual_currency_cost=None)


def summarize(kit, release, dataset):
    from grading import grade_decisions
    protocol = study.read(release / "PROTOCOL.json")
    assert study.checksum((release / "PROTOCOL.json").read_bytes()) == study.read(release / "PROTOCOL_FROZEN.json")["sha256"]
    assert study.checksum((HERE / "external.py").read_bytes()) == protocol["code"]
    assert study.native_sources() == protocol["source_files"]
    requests = study.read(release / "REQUESTS.json")
    assert study.checksum((release / "REQUESTS.json").read_bytes()) == protocol["requests"]
    cohort, families, bundles = read_sources(kit, dataset, protocol, requests)
    predictions = study.read(release / "PREDICTIONS.json")
    assert set(predictions) == set(study.CELLS)
    basis = analysis_basis()
    groups = basis.group_ids(cohort, families)
    counts, cases = {}, {}
    with TemporaryDirectory() as scratch:
        for cell in study.CELLS:
            counts[cell], cases[cell] = {}, {}
            for stage in ("primary", "native"):
                decisions = {r["case"]:r[stage] for r in predictions[cell]}
                folder = Path(scratch) / cell / stage
                study.write(folder / "predictions.json", [dict(case=c, decision=d) for c,d in decisions.items()])
                scores = grade_decisions(kit, folder, cohort, decisions)["by_case"]
                upstream = grade_native(bundles, decisions)
                for case, values in scores.items():
                    assert values["structured_exact"] == upstream[case]
                cases[cell][stage] = scores
                counts[cell][stage] = {name:dict(n=len(ids), **{scorer:{
                    metric:sum(scores[c][scorer][metric] for c in ids) for metric in ("agent","step","joint")}
                    for scorer in ("official_text","structured_exact")}) for name,ids in groups.items()}
    analysis = {}
    for draw in ("A","B"):
        left, right = (draw+"_"+method for method in ("atap","corex"))
        a, b = ({r["case"]:r["primary"] for r in predictions[c]} for c in (left, right))
        for stage in ("primary","native"):
            scored = [{case:int(s[stage][case]["official_text"]["joint"]) for case in families}
                      for s in (cases[left], cases[right])]
            paired = basis.paired(*scored, families)
            paired["both_correct"] = sum(scored[0][c] and scored[1][c] for c in families)
            paired["either_correct"] = sum(scored[0][c] or scored[1][c] for c in families)
            if stage == "primary":
                paired["same_coordinates"] = sum(a[c] is not None and a[c] == b[c] for c in families)
            analysis[draw+"_"+stage] = paired
    diff = {c:sum(int(cases[d+"_corex"]["primary"][c]["official_text"]["joint"]) -
                  int(cases[d+"_atap"]["primary"][c]["official_text"]["joint"]) for d in ("A","B")) for c in families}
    analysis["pooled_primary"] = dict(delta=sum(diff.values()), n=2*len(families),
        percentage_points=round(100*sum(diff.values())/(2*len(families)),4), family_interval_pp=basis.family_interval(diff,families,2))
    agreement = {}
    for method in ("atap","corex"):
        left,right = (predictions[d+"_"+method] for d in ("A","B"))
        agreement[method] = sum(a["primary"] is not None and a["primary"] == b["primary"] for a,b in zip(left,right))
    output = dict(counts=counts, comparison=analysis, same_primary_between_draws=agreement,
                  family_count=len(set(families.values())), upstream_checked_per_stage=len(families),
                  official_scorer_sha256=study.checksum((kit/"scoring/evaluate.py").read_bytes()),
                  predictions_sha256=study.checksum((release/"PREDICTIONS.json").read_bytes()))
    return {"SCORES.json":output, "CASE_SCORES.json":cases, "USAGE.json":audit_charges(predictions,requests,cohort)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,default=study.OUT)
    cli.add_argument("--kit",type=Path,default=study.KIT)
    cli.add_argument("--atap",type=Path,default=study.UP)
    cli.add_argument("--dataset",type=Path,default=study.DATA,help="Who&When directory containing both source splits")
    cli.add_argument("--write",action="store_true",help="Seal new metrics after verifying the independent replay file")
    args=cli.parse_args()
    kit, folder = args.kit.resolve(), args.release.resolve()
    study.KIT, study.UP = kit, args.atap.resolve()
    study.load_native()
    if args.write:
        assert (folder/"REPLAYED.json").read_bytes() == (folder/"PREDICTIONS.json").read_bytes()
    results=summarize(kit,folder,args.dataset.resolve())
    for name,data in results.items():
        if args.write:
            study.write(folder/name,data)
        else:
            assert (folder/name).read_bytes() == study.canonical(data), name
    print("Official joint:",{k:v["primary"]["all"]["official_text"]["joint"] for k,v in results["SCORES.json"]["counts"].items()})
    print("Distinct provider replies:",results["USAGE.json"]["physical_replies"])


if __name__ == "__main__":
    main()
