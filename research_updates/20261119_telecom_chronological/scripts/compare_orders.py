"""Join the two frozen Telecom learning experiments by task and control receipt order."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import verify_order
import verify_release


ROOT = Path(__file__).resolve().parents[2]
FULL = "full_learning"
FROZEN = "frozen_learning"
DEFAULT_OUT = ROOT / "runs/tau2_telecom_order_audit_20261123"


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == raw, path
    else:
        with path.open("xb") as handle:
            handle.write(raw)
    return sha256(raw).hexdigest()


def direction(value):
    return "save" if value < 0 else ("increase" if value > 0 else "tie")


def measurements(source, counts):
    left, right = source[FROZEN], source[FULL]
    assert not left["planner_decisions"]
    return dict(ordinal=source["index"] + 1, planning=right["planner_decisions"],
                learned_policy_update=right["policy_changed"], reward=[left["reward"], right["reward"]],
                calls=right["calls"]-left["calls"], tokens=right["tokens"]-left["tokens"],
                tool_calls=counts[FULL]["total"]-counts[FROZEN]["total"],
                quota_reads=counts[FULL]["quota_reads"]-counts[FROZEN]["quota_reads"])


def compare(legacy, reorder, dest):
    verify_release.verify(legacy)
    verify_order.verify(reorder)
    assert load(legacy / "PROTOCOL.json")["native"] == load(reorder / "PROTOCOL.json")["native"]
    original = load(legacy / "PAIRS.json")
    new = load(reorder / "CASES.json")
    assert len(original) == len(new) == 114
    assert {r["case"] for r in original} == {r["case"] for r in new}
    first_sequences = {(r["index"], r["arm"]): r for r in
                       load(legacy / "HISTORICAL_WIRE_AUDIT.json")["per_sequence"]}
    native_tool_counts = load(legacy / "LINEAGE.json")["actual_tool_counts"]
    first_branch = {r["response_id_sha256"] for r in load(legacy / "RECEIPTS_HASHED.json")}
    second_branch = {r["response_id_sha256"] for r in load(reorder / "RECEIPTS_HASHED.json")}
    assert not first_branch & second_branch
    cases = {}
    for r in new:
        index = r["original_index"]
        old = original[index]
        if old["case"] != r["case"]:
            raise ValueError(f"Case changed at original index {index}")
        old_control, control = old[FROZEN], r[FROZEN]
        assert not control["new_calls"] and control["calls"] == control["cached_calls"]
        assert all(control[k] == old_control[k] for k in ("reward", "calls", "tokens", "roles"))
        assert control["ordered_ids_hash"] == first_sequences[index, FROZEN]["sequence_of_provider_ids_sha256"]
        counts = native_tool_counts[index]
        assert counts["case_number"] == index + 1
        assert counts[FROZEN] == r[FROZEN]["tool_usage"]
        cases[r["case"]] = dict(original=measurements(old, counts),
                                reordered=measurements(r, {a: r[a]["tool_usage"] for a in (FULL, FROZEN)}),
                                control_calls=control["calls"], control_sequence_sha256=control["ordered_ids_hash"])

    numeric = ("calls", "tokens", "tool_calls", "quota_reads")
    agreement = {k: Counter(direction(c["original"][k]) + "/" + direction(c["reordered"][k])
                            for c in cases.values()) for k in numeric}
    activity, grouped, influential = {}, {}, {}
    for order in ("original", "reordered"):
        controls = {case: data[order] for case, data in cases.items()}
        counts = Counter()
        for row in controls.values():
            counts.update(row["planning"])
        activity[order] = dict(tasks=sum(bool(r["planning"]) for r in controls.values()), decisions=counts)
        grouped[order] = {key: dict(number=len(group), deltas={k: sum(r[k] for r in group) for k in numeric})
                          for key, group in (
                              ("all", list(controls.values())),
                              ("planner", [v for v in controls.values() if v["planning"]]),
                              ("no_planner", [v for v in controls.values() if not v["planning"]]),
                          )}
        influential[order] = {
            metric: {
                "largest_savings": sorted([[r["ordinal"], r[metric]] for r in controls.values()],
                                          key=lambda p: (p[1], p[0]))[:5],
                "largest_increase": sorted([[r["ordinal"], r[metric]] for r in controls.values()],
                                           key=lambda p: (-p[1], p[0]))[:5],
            } for metric in ("calls", "tokens")
        }
    both = sum(all(bool(v[o]["planning"]) for o in ("original", "reordered")) for v in cases.values())
    control_slots = sum(c["control_calls"] for c in cases.values())
    assert control_slots == 3800
    case_hash = save(dest / "ORDER_CASES.json", cases)
    report = dict(cases=114, matched_control_sequences=114, shared_control_call_occurrences=control_slots,
                  directions=agreement, planner=activity, planner_both=both, group_deltas=grouped, extremes=influential,
                  cases_sha256=case_hash)
    print("Telecom order audit", save(dest / "ORDER_RESULTS.json", report), json.dumps(report, sort_keys=True))


def mechanism_timing(dest, quota_proof):
    forks = load(dest / "FORK_CASES_LOCAL.json")
    execution = load(quota_proof / "QUOTA_EVENTS_LOCAL.json")
    order = load(dest / "ORDER_CASES.json")
    totals = {}
    for name, records in execution.items():
        counts = {}
        for c, row in records.items():
            f = forks[name][c]
            assert len(row["findings"]) == order[c][name]["planning"]["reuse_account_evidence"]
            by_phase = counts.setdefault(f["category"], Counter())
            for event in row["findings"]:
                assert event["calls_for_proposal"] == 0
                # At this local decision no model is called. The ordinal is
                # the last reply already consumed when the decision was made.
                when = "before" if event["logical_call"] <= f["logical_prefix"] else "after"
                by_phase[when] += 1
        totals[name] = counts
    print("Quota edit timing", save(dest / "MECHANISM_TIMING.json", totals), json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy", type=Path, default=ROOT / "runs/tau2_telecom_learning114_20261119_01")
    p.add_argument("--reorder", type=Path, default=ROOT / "runs/tau2_telecom_official_order114_20261119_01")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--quota-proof", type=Path)
    args = p.parse_args()
    if args.quota_proof is None:
        compare(args.legacy, args.reorder, args.out)
    else:
        mechanism_timing(args.out, args.quota_proof)
