"""Recalculate the 40 task pairs using the shareable per-call and per-task records. Standard library only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paired(tasks, before, after):
    groups = {"both_success": [], "both_failure": [], "gained": [], "lost": []}
    for task in tasks:
        left, right = before[task], after[task]
        key = ("both_success" if left else "both_failure") if left == right else ("gained" if right else "lost")
        groups[key].append(task)
    groups["net"] = len(groups["gained"]) - len(groups["lost"])
    return groups


def audit_arm(root, arm, plan):
    audit_file = root / arm / "AUDIT.json"
    fee_file = root / arm / "RECEIPTS_HASHED.json"
    audited, receipts = read(audit_file), read(fee_file)
    assert audited["protocol"] == digest(root / "PROTOCOL.json") and audited["receipts"] == digest(fee_file)
    assert audited["sdk_replay_verified"] and audited["actual_cost_cny"] is None
    cases = audited["per_task"]
    assert [r["task"] for r in cases] == plan["sample"]
    by_task = defaultdict(list)
    used_ids = set()
    for receipt in receipts:
        assert receipt["arm"] == arm and receipt["status"] == "COMPLETE" and receipt["model"] == "deepseek-flash"
        assert receipt["role"] in {"agent", "user", "judge"}
        for key in ("request", "decoded_response_sha256", "response_id_sha256"):
            assert len(bytes.fromhex(receipt[key])) == 32
        response_id = receipt["response_id_sha256"]
        assert response_id not in used_ids
        used_ids.add(response_id)
        counts = receipt["usage"]
        assert counts["prompt_tokens"] + counts["completion_tokens"] == counts["total_tokens"]
        if "prompt_cache_hit_tokens" in counts and "prompt_cache_miss_tokens" in counts:
            assert counts["prompt_cache_hit_tokens"] + counts["prompt_cache_miss_tokens"] == counts["prompt_tokens"]
        by_task[receipt["task"]].append(receipt)
    assert list(by_task) == plan["sample"]
    verdicts, activations = {}, {}
    totals = defaultdict(Counter)
    for row in cases:
        task = row["task"]
        records = by_task[task]
        assert [r["ordinal"] for r in records] == list(range(row["call_count"]))
        assert sum(r["usage"]["total_tokens"] for r in records) == row["tokens"]
        assert row["reward"] in (0.0, 1.0) and row["success"] == (row["reward"] == 1)
        assert row["termination"] != "infrastructure_error"
        assert row["required_nl"] == row["scored_nl"] and bool(row["scored_nl"]) == any(r["role"] == "judge" for r in records)
        verdicts[task] = row["success"]
        if row["events"]:
            activations[task] = [e.get("condition") or e["kind"] for e in row["events"]]
        usage_by_role = defaultdict(Counter)
        for r in records:
            usage = usage_by_role[r["role"]]
            usage["calls"] += 1
            for field in ("total_tokens", "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                if field in r["usage"]:
                    usage[field] += r["usage"][field]
        for role, usage in usage_by_role.items():
            assert usage["calls"] <= plan["role_caps"] and usage["total_tokens"] <= plan["role_token_cap"]
            totals[role].update(usage)
    n_calls = sum(x["calls"] for x in totals.values())
    n_tokens = sum(x["total_tokens"] for x in totals.values())
    assert n_calls == audited["calls"] == len(receipts) <= plan["batch_calls_per_arm"]
    assert n_tokens == audited["tokens"] <= plan["batch_tokens_per_arm"]
    assert len(cases) == audited["n"] == audited["scored"] == 40
    assert sum(verdicts.values()) == audited["successes"]
    assert sorted((k, v["calls"]) for k, v in totals.items()) == sorted(audited["role_counts"].items())
    assert len(activations) == audited["cases_with_notes"]
    diagnosis = read(root / arm / "DB_DIAGNOSIS.json")
    failed = [case for case in cases if not case["success"]]
    assert [r["task"] for r in diagnosis["per_failure"]] == [r["task"] for r in failed]
    for case, detail in zip(failed, diagnosis["per_failure"], strict=True):
        assert detail["db_match"] == bool(case["breakdown"]["DB"])
        assert bool(detail["failed_assertions"]) != bool(case["breakdown"]["NL_ASSERTION"])
        assert bool(detail["differences"]) != detail["db_match"]
        assert (detail["predicted_db_sha"] == detail["expected_db_sha"]) == detail["db_match"]
    summary = dict(cases=len(cases), successes=sum(verdicts.values()), calls=n_calls, tokens=n_tokens,
                   roles=dict(totals), activations=activations, scored_nl=sum(r["scored_nl"] for r in cases),
                   failed_database=diagnosis["failed_database"],failed_nl=diagnosis["failed_nl"],
                   fingerprints=dict(Counter(r["fingerprint"] or "(omitted)" for r in receipts)),
                   terminated=dict(Counter(r["termination"] for r in cases)), cases_requiring_nl=sum(bool(r["required_nl"]) for r in cases))
    return summary, verdicts, used_ids


def compare(root, archive):
    plan = read(root / "PROTOCOL.json")
    assert digest(root / "PROTOCOL.json") == read(root / "PROTOCOL_FROZEN.json")["sha256"]
    historical = read(archive)
    tasks = plan["sample"]
    assert len(set(tasks)) == len(tasks) == 40 and [r["task"] for r in historical["per_task"]] == tasks
    assert (plan["peer"], plan["upstream"], plan["seed"], plan["models"]) == (
        historical["peer"], historical["official"], historical["seed"], historical["model"])
    summary, scores = {}, {}
    all_ids = set()
    for name in ("native", "verification"):
        stats, outcomes, identifiers = audit_arm(root, name, plan)
        assert all_ids.isdisjoint(identifiers)
        all_ids.update(identifiers)
        summary[name], scores[name] = stats, outcomes
    old = {arm: {row["task"]: row[key]["success"] for row in historical["per_task"]}
           for arm, key in (("native", "native"), ("verification", "repair"))}
    for arm, archive_name in (("native","native"), ("verification","repair")):
        assert sum(old[arm].values()) == historical["counts"][archive_name]["successes"]
    first = read(root/"FIRST_REPLY.json")
    assert [r["task"] for r in first["per_task"]] == tasks
    assert first["shared_first_request"] == sum(r["native_request"]==r["verification_request"] for r in first["per_task"])
    assert first["distinct_initial_user_response_on_shared_request"] == sum(
        r["native_request"]==r["verification_request"] and r["native_visible_response_sha"]!=r["verification_visible_response_sha"]
        for r in first["per_task"])
    captured = read(root/"MODEL_REQUEST_SETTINGS.json")
    assert captured["protocol"] == digest(root/"PROTOCOL.json")
    for arm in scores:
        initial={r["task"]:r for r in read(root/arm/"RECEIPTS_HASHED.json") if r["ordinal"]==0}
        assert all(r[arm+"_request"]==initial[r["task"]]["request"] and initial[r["task"]]["role"]=="user" for r in first["per_task"])
        modes = Counter()
        for group in captured["arms"][arm]:
            modes[group["role"]] += group["calls"]
        assert dict(modes) == {role:s["calls"] for role,s in summary[arm]["roles"].items()}
    paired_new = paired(tasks, scores["native"], scores["verification"])
    tokens = sum(arm["tokens"] for arm in summary.values())
    return dict(arms=summary, new_calls=len(all_ids), new_reported_tokens=tokens, actual_cost_cny=None,
                archived_counts=historical["counts"], archive_sha256=digest(archive), protocol_sha256=digest(root/"PROTOCOL.json"),
                paired_fresh=paired_new, paired_archive=paired(tasks, old["native"], old["verification"]),
                first_draw={k:v for k,v in first.items() if k!="per_task"},
                change_from_archive={k: paired(tasks, old[k], scores[k]) for k in scores},
                archived_activations=historical["recorded_interventions"],
                per_task=[dict(task=task, old_native=old["native"][task], old_verification=old["verification"][task],
                               new_native=scores["native"][task], new_verification=scores["verification"][task]) for task in tasks])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive-audit", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    archive = args.archive_audit or args.fresh.parent / "AUDIT.json"
    result = compare(args.fresh, archive)
    output = args.fresh / "COMPARISON.json"
    if args.check or output.exists():
        assert read(output) == result
    else:
        with output.open("x",encoding="utf-8",newline="\n") as handle:
            json.dump(result,handle,indent=2,ensure_ascii=False,sort_keys=True)
    print("Strict successes per 40:", {k:v["successes"] for k,v in result["arms"].items()},
          "provider returns:", result["new_calls"], "tokens:", result["new_reported_tokens"])
