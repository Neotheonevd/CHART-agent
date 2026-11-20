"""Recompute outcome, divergence and cost tables from published native episode records."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf8")).hexdigest()


def contrast(cases, ids, a, b):
    wins, losses, divergences = [], [], Counter()
    for task in ids:
        x, y = cases[task][a], cases[task][b]
        if x["success"] and not y["success"]:
            wins.append(task)
        if y["success"] and not x["success"]:
            losses.append(task)
        if b == "peer" and x.get("first_difference_vs_peer"):
            divergences[x["first_difference_vs_peer"]["role"]] += 1
    return dict(wins=wins, losses=losses, ties=len(ids) - len(wins) - len(losses), net=len(wins) - len(losses),
                first_difference=dict(divergences))


def compute(protocol, cases, receipts, reference):
    flags = ("scored", "success", "questions", "repeated_questions", "open_at_item", "address_after_item", "address_before_item",
             "calls", "tokens", "reviews", "changed_review", "question_after_review")
    physical = receipts["physical"]
    previous_ids = {r["id_sha"] for g in reference["physical"].values() for case in g.values() for r in case.values()}
    previous_ids.update(reference["older_retail_ids"])
    unique, resource = set(), Counter()
    totals, comparisons, source = {}, {}, {}
    known = set(protocol["known_design"])
    fresh_net = Counter()
    for group, ids in protocol["cases"].items():
        assert set(ids) == set(cases[group]) == set(physical[group])
        group_source = source[group] = Counter()
        table = totals[group] = {}
        for case, records in physical[group].items():
            for slot, r in records.items():
                assert slot == digest([r["parent"], r["role"], r["request"]])
                assert r["tokens"] == r["prompt"] + r["completion"] and r["model"] == "deepseek-flash"
                assert r["id_sha"] not in unique
                unique.add(r["id_sha"])
                from_parent = r["source"] == "original_peer"
                assert from_parent == (r["id_sha"] in previous_ids)
                assert not from_parent or group.startswith("archive")
                if from_parent:
                    original = reference["physical"][receipts["origins"][group]][case][slot]
                    assert all(original[k] == r[k] for k in ("role", "parent", "request", "response", "id_sha", "tokens"))
                kind = "original_peer" if from_parent else "new"
                for acc in (group_source, resource):
                    acc[kind + "_responses"] += 1
                    acc[kind + "_tokens"] += r["tokens"]
                    acc[kind + "_prompt"] += r["prompt"]
                    acc[kind + "_completion"] += r["completion"]
        for mode in protocol["arms"]:
            summary = {flag: 0 for flag in flags}
            summary.update(scheduled=len(ids), cases_reviewed=[], cases_open_at_item=[], cases_after_item=[])
            for task in ids:
                row = cases[group][task][mode]
                assert row["scored"] or (not row["success"] and row["missing"])
                if not row["scored"]:
                    continue
                assert (abs(row["reward"] - 1) <= 1e-6) == row["success"]
                chain = "root"
                usage, role_usage = Counter(), Counter()
                for slot in row["slots"]:
                    r = physical[group][task][slot]
                    assert r["parent"] == chain
                    chain = digest([slot, r["response"]])
                    usage["tokens"] += r["tokens"]
                    role_usage[(r["role"], "calls")] += 1
                    role_usage[(r["role"], "tokens")] += r["tokens"]
                assert len(row["slots"]) == row["calls"] and row["tokens"] == usage["tokens"]
                assert all(v <= protocol["calls_per_role" if kind == "calls" else "tokens_per_role"] for (_, kind), v in role_usage.items())
                assert row["reviews"] == len(row["actions"]) and row["questions"] == len(row["question_at"])
                assert row["open_at_item"] == len(row["open_item_events"])
                assert row["address_after_item"] == sum(w["after_item"] for w in row["address_writes"])
                assert row["address_before_item"] == sum(w["before_item"] for w in row["address_writes"])
                assert row["changed_review"] == sum(not x["unchanged"] for x in row["actions"])
                assert row["question_after_review"] == sum(x["asked_question"] for x in row["actions"])
                if mode == "peer":
                    assert not row["actions"]
                peer = cases[group][task]["peer"]
                if peer["scored"] and mode != "peer" and not row["reviews"]:
                    assert row["slots"] == peer["slots"] and row["conversation"] == peer["conversation"] and row["grade"] == peer["grade"]
                for flag in flags:
                    summary[flag] += row[flag]
                for flag, listing in (("reviews", "cases_reviewed"), ("open_at_item", "cases_open_at_item"), ("address_after_item", "cases_after_item")):
                    if row[flag]:
                        summary[listing].append(task)
            table[mode] = summary
        comparisons[group] = {}
        for a, b in (("experience", "peer"), ("experience", "neutral"), ("experience", "policy"), ("policy", "peer"), ("neutral", "peer")):
            key = a + "_vs_" + b
            subsets = {"all": ids, "outside_design": [k for k in ids if k not in known]}
            comparisons[group][key] = {label: contrast(cases[group], subset, a, b) for label, subset in subsets.items()}
            if group.startswith("fresh"):
                fresh_net[key] += comparisons[group][key]["outside_design"]["net"]
    gates = dict(no_group_loses_to_peer=all(c["experience_vs_peer"]["all"]["net"] >= 0 for c in comparisons.values()),
                 net_gain_vs_peer_on_fresh_outside_design=fresh_net["experience_vs_peer"] > 0,
                 net_gain_vs_neutral_on_fresh_outside_design=fresh_net["experience_vs_neutral"] > 0,
                 net_gain_vs_policy_on_fresh_outside_design=fresh_net["experience_vs_policy"] > 0)
    return dict(totals=totals, contrasts=comparisons, fresh_outside_design_net=dict(fresh_net), resources=dict(resource),
                resources_by_group=source, unavailable=receipts["unresolved"], actual_cny=None, gates=gates,
                adopt_for_success=all(v for k, v in gates.items() if "vs_policy" not in k),
                credit_learning=gates["net_gain_vs_policy_on_fresh_outside_design"])


def verify(root, parent):
    spec = read(root / "PROTOCOL.json")
    assert file_hash(root / "PROTOCOL.json") == read(root / "PROTOCOL_FROZEN.json")["sha256"]
    if (root / "scripts").is_dir():
        assert all(file_hash(root / "scripts" / n) == h for n, h in spec["code"].items())
    assert file_hash(parent / "PROTOCOL.json") == spec["parent_protocol"]
    a, b = read(root / "CASES.json"), read(root / "RECEIPTS.json")
    assert file_hash(parent / "RECEIPTS.json") == b["reference"]
    report = compute(spec, a, b, read(parent / "RECEIPTS.json"))
    assert report == read(root / "RESULTS.json")
    manifests = read(root / "NATIVE_REPLAYS.json")
    frozen = read(root / "EPISODES_SEALED.json")
    for g, entry in manifests.items():
        serialized = json.dumps(frozen[g], ensure_ascii=False, sort_keys=True, indent=2).encode("utf8")
        assert sha256(serialized).hexdigest() == entry["sealed"]
    assert all(v["sealed"] == v["replayed"] for v in manifests.values())
    assert set(manifests) == set(spec["cases"])
    assert all(file_hash(root / n) == h for n, h in read(root / "FROZEN.json").items())
    print("verified", sum(map(len, spec["cases"].values())), "paired episodes across", len(spec["arms"]), "configurations",
          report["resources"], report["gates"])
    return dict(comparisons=sum(map(len, spec["cases"].values())), arms=len(spec["arms"]),
                scores=file_hash(root / "RESULTS.json"), seals=file_hash(root / "FROZEN.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out, args.parent)
    assert result == read(args.out / "VERIFIED.json")
