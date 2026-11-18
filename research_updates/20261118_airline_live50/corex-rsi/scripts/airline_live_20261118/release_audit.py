"""Export checkable, content-free request receipts and verify the public Airline results."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def export(directory):
    records = []
    check_counts = []
    for row in read(directory / "SCORES.json")["per_task"]:
        case = row["task"]
        adjusted = directory / "cases" / case
        bank = directory.parent / "cases" / case / "bank"
        membership = defaultdict(list)
        for arm in row["arms"]:
            history = read(adjusted / f"{arm}.json")["sequence"]
            grade = read(adjusted / f"{arm}.reward.json")
            for call in history + grade["judge_sequence"]:
                membership[call["slot"]].append(arm)
            native = grade["official"]
            checks = native.get("communicate_checks") or []
            check_counts.append(dict(task=case, arm=arm, required=len(checks), communicated=sum(c["met"] for c in checks),
                                     auxiliary=len(native.get("nl_assertions") or [])))
        for slot in sorted(bank.iterdir()):
            receipt, = read(slot / "api.json")["receipts"]
            wire = (slot / receipt["wire_response_file"]).read_bytes()
            assert receipt["response_sha256"] == sha(wire)
            assert receipt["status"] == "COMPLETE" and receipt["http_status"] == 200
            usage = receipt["usage"]
            records.append(dict(task=case, role=receipt["audit_role"], model=receipt["response_model"],
                arms=membership.pop(slot.name, []), request_hash=receipt["request_hash"],
                response_hash=sha(wire), response_id_hash=sha(receipt["response_id"].encode()),
                usage={key:usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                   "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}))
        assert not membership
    with (directory / "RECEIPTS.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    (directory / "OFFICIAL_CHECK_COUNTS.json").write_text(
        json.dumps(check_counts, indent=2) + "\n", encoding="utf-8")


def audit(directory):
    scores = read(directory / "SCORES.json")
    checks = {(v["task"],v["arm"]):v for v in read(directory / "OFFICIAL_CHECK_COUNTS.json")}
    receipts = [json.loads(line) for line in (directory / "RECEIPTS.jsonl").read_bytes().splitlines()]
    digest_ids = {receipt["response_id_hash"] for receipt in receipts}
    assert len(digest_ids) == len(receipts) == scores["physical_usage"]["calls"]
    assert Counter(r["model"] for r in receipts) == scores["models"]
    assert Counter(r["role"] for r in receipts) == scores["roles"]
    assert scores["statuses"] == {"COMPLETE": len(receipts)}
    for key, total in scores["usage_details"].items():
        assert sum(r["usage"][key] for r in receipts) == total
    assert sum(r["usage"]["total_tokens"] for r in receipts) == scores["physical_usage"]["tokens"]
    usage_by_arm = defaultdict(Counter)
    for receipt in receipts:
        u = receipt["usage"]
        assert u["prompt_tokens"] + u["completion_tokens"] == u["total_tokens"]
        assert u["prompt_cache_hit_tokens"] + u["prompt_cache_miss_tokens"] == u["prompt_tokens"]
        assert len(receipt["arms"]) == len(set(receipt["arms"]))
        for arm in receipt["arms"]:
            per_case = usage_by_arm[receipt["task"],arm]
            per_case["calls"] += 1
            per_case["tokens"] += u["total_tokens"]
    assert len({row["task"] for row in scores["per_task"]}) == scores["n"]
    for arm, totals in scores["arms"].items():
        cases = []
        for row in scores["per_task"]:
            result = row["arms"][arm]
            assert result["reward"] == result["db"] * result["communication"]
            check = checks.pop((row["task"], arm))
            assert 0 <= check["communicated"] <= check["required"]
            assert result["communication"] == (check["required"] == check["communicated"])
            assert all(usage_by_arm[row["task"],arm][k] == result[k] for k in ("calls","tokens"))
            cases.append(result)
        for reported, per_case in (("successes","reward"),("database","db"),("communication","communication"),
                                   ("triggered","activated"),("logical_calls","calls"),("logical_tokens","tokens")):
            assert sum(x[per_case] for x in cases) == totals[reported]
    for name, left, right in (("evidence_vs_native", "evidence", "native"), ("evidence_vs_neutral", "evidence", "neutral")):
        paired = scores[name]
        wins, losses = [], []
        for row in scores["per_task"]:
            a, b = (row["arms"][key]["reward"] for key in (left, right))
            if a > b:
                wins.append(row["task"])
            elif a < b:
                losses.append(row["task"])
        assert wins == paired["wins"] and losses == paired["losses"]
        assert paired["ties"] + len(wins) + len(losses) == paired["paired"] == scores["n"]
    assert not checks
    print(json.dumps(dict(tasks=scores["n"], physical_calls=len(receipts),
                          tokens=scores["physical_usage"]["tokens"],
                          successes={a:v["successes"] for a,v in scores["arms"].items()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Folder containing SCORES.json and RECEIPTS.jsonl")
    parser.add_argument("--export", action="store_true", help="Create the ledger from locally held raw receipts first")
    args = parser.parse_args()
    if args.export:
        export(args.results)
    audit(args.results)
