"""Reconstruct the single-read table and native outcome contrasts from portable receipts."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def audit(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    def file_hash(name):
        return sha256((root / name).read_bytes()).hexdigest()

    protocol = read("PROTOCOL.json")
    assert read("PROTOCOL_FROZEN.json") == {"sha256": file_hash("PROTOCOL.json")}
    for name, expected in read("TRAINING_FROZEN.json").items():
        assert file_hash(name) == expected

    faults = sorted(protocol["faults"])
    rule = read("FITTED_RULE.json")
    probes = rule["probe_order"]
    reference = read("TRAINING_COHORT.json")
    evidence = read("TRAINING_WITNESSES.json")
    evaluation = read("EVALUATION_COHORT.json")
    branches = read("NATIVE_BRANCHES.json")
    results = read("RESULTS.json")
    known = {i["checkpoint"] for i in reference if i["healthy"]}
    held = {i["checkpoint"] for i in evaluation if i["healthy"]}
    assert not {x["task"] for x in reference} & {x["task"] for x in evaluation}
    assert set((i["checkpoint"], i["fault"]) for i in evidence) == {(c, f) for c in known for f in faults}
    assert len(evidence) == len(known) * len(faults)
    counts = {f: {q: Counter() for q in probes} for f in faults}
    for i in evidence:
        assert set(i["observations"]) == set(probes)
        assert i["own_repair_restored"] == i["repair_receipts"][-1]["mms_after"]
        if i["symptom_failed"] and i["own_repair_restored"]:
            for q, result in i["observations"].items():
                counts[i["fault"]][q][result] += 1
    assert counts == rule["counts"]
    expected_global = Counter()
    for a, b in combinations(faults, 2):
        values = {}
        for query in probes:
            merged = Counter()
            for fault in (a, b):
                records = counts[fault][query]
                for outcome, frequency in records.items():
                    prob = Fraction(frequency, sum(records.values()))
                    merged[outcome] = max(merged[outcome], prob)
            values[query] = sum(merged.values()) / 2
            expected_global[query] += values[query]
        entry = rule["pair_queries"][a + "|" + b]
        assert entry["query"] == max(probes, key=values.get)
        assert entry["training_separation"] == {q: str(v) for q, v in values.items()}
    assert rule["global_query"] == max(probes, key=expected_global.get)

    index = {(i["checkpoint"], tuple(i["pair"]), tuple(i["active"])) for i in branches}
    assert len(index) == len(branches)
    assert index == {(s, (a, b), active) for s in held for a, b in combinations(faults, 2)
                     for active in ((a,), (b,), (a, b))}
    contrasts, by_pair, seen = {}, {}, Counter()
    for row in branches:
        a, b = row["pair"]
        assert row["seen_checkpoint"] == (row["checkpoint"] in known)
        assert row["injected_state"] and set(row["observations"]) == set(probes)
        for fault, other in ((a, b), (b, a)):
            path = row["paths"][fault]
            for key, source in (("first_receipts", fault), ("second_receipts", other)):
                assert [r["tool"] for r in path[key]] == [name for name, args in protocol["faults"][source][1]]
                assert all(len(r["receipt"]) == len(r["state_after"]) == 64 for r in path[key])
                seen["executed_writes"] += len(path[key])
            assert path["first_receipts"][-1]["mms_after"] == path["first"]
            assert path["second_receipts"][-1]["mms_after"] == path["both"]
        firsts = [p["first"] for p in row["paths"].values()]
        ends = [p["both"] for p in row["paths"].values()]
        assert row["needs_both"] == (row["symptom_failed"] and not any(firsts) and any(ends))
        for arm, val in row["arms"].items():
            if arm not in ("manual_left", "manual_right"):
                query = val["query"]
                read_key = row["observations"][query]
                probs = [Fraction(counts[f][query][read_key], sum(counts[f][query].values())) for f in (a, b)]
                assert val["first"] == (a if probs[0] >= probs[1] else b)
                assert val["unresolved"] == (probs[0] == probs[1])
                assert val["unseen_observation"] == (max(probs) == 0)
            path = row["paths"][val["first"]]
            assert val["first_restored"] == path["first"]
            assert val["follow"] == (arm == "unconditional_both" or (arm != "no_residual" and not path["first"]))
            assert val["final_restored"] == (path["both"] if val["follow"] else path["first"])
            assert val["writes"] == len(path["first_receipts"]) + val["follow"] * len(path["second_receipts"])
        if not row["symptom_failed"]:
            continue
        seen["verified_joint_worlds"] += row["needs_both"]
        if len(row["active"]) != 1:
            continue
        target, = row["active"]
        choices = row["arms"]
        group = by_pair.setdefault(a + "|" + b, Counter())
        group["single_worlds"] += 1
        group["correct_pair"] += choices["pair"]["first"] == target
        group["correct_global"] += choices["global"]["first"] == target
        group["correct_manual_left"] += choices["manual_left"]["first"] == target
        group["correct_manual_right"] += choices["manual_right"]["first"] == target
        for comparator in ("terminal", "global", "manual_left", "manual_right"):
            left, right = choices["pair"], choices[comparator]
            tally = contrasts.setdefault(comparator, Counter())
            tally["different_reads"] += left["query"] != right["query"]
            tally["different_first"] += left["first"] != right["first"]
            tally["win"] += left["first"] == target and right["first"] != target
            tally["loss"] += left["first"] != target and right["first"] == target

    grouping = results["groups"]["all"]
    assert seen["verified_joint_worlds"] == grouping["verified_both_necessary"]
    for c, v in contrasts.items():
        assert v["win"] - v["loss"] == grouping["arms"]["pair"]["correct_single_first"] - grouping["arms"][c]["correct_single_first"]
    devices = {x["device"] for x in reference if x["healthy"]}
    eval_devices = {x["device"] for x in evaluation if x["healthy"]}
    return {
        "native_rows": len(branches), "native_repair_orders": 2*len(branches),
        "training_witnesses": len(evidence), "training_applicable": sum(x["symptom_failed"] and x["own_repair_restored"] for x in evidence),
        "training_setup_errors": sum(x["setup_errors"] for x in reference), "evaluation_setup_errors": sum(x["setup_errors"] for x in evaluation),
        "training_healthy": sum(x["healthy"] for x in reference),
        "distinct_eval_devices_absent_in_training": len(eval_devices-devices), "paired_single_results": contrasts,
        "per_fault_pair": by_pair, "actual_test_replay_events": seen,
        "files": {n: file_hash(n) for n in ("FITTED_RULE.json", "TRAINING_FROZEN.json", "EVALUATION_COHORT.json", "NATIVE_BRANCHES.json", "RESULTS.json")},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = audit(args.out)
    target = args.out / "PAIR_AUDIT.json"
    if args.write and not target.exists():
        with target.open("xb") as stream:
            stream.write(encoded(result))
    if target.read_bytes() != encoded(result):
        raise ValueError("The stored contrasts differ from the native branches")
    print(result["native_rows"], "worlds,", result["native_repair_orders"], "native repair orders.", result["paired_single_results"])
