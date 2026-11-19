"""Validate every shared response against the independent baseline and recalculate the four paired ablations."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root, cohort):
    frozen = read(root/"PROTOCOL_FROZEN.json")
    subjects = frozen["tasks"]
    assert subjects == read(cohort/"PROTOCOL.json")["sample"] and len(set(subjects)) == 40
    assert frozen["cohort"] == sha(cohort/"PROTOCOL.json")
    base = read(cohort/"verification/AUDIT.json")
    base_per_task = {r["task"]:r for r in base["per_task"]}
    full_calls = defaultdict(list)
    known_ids = set()
    for arm in ("native","verification"):
        for fee in read(cohort/arm/"RECEIPTS_HASHED.json"):
            assert fee["response_id_sha256"] not in known_ids
            known_ids.add(fee["response_id_sha256"])
            if arm == "verification":
                full_calls[fee["task"]].append(fee)
    paid_calls, paid_tokens = 0, 0
    results = {}
    for name in frozen["design"]["components"]:
        branch = root/name
        score_file, fee_file=branch/"RESULTS.json",branch/"CALLS_HASHED.json"
        report, ledger=read(score_file),read(fee_file)
        check = read(branch/"OFFLINE_CHECK.json")
        assert check["outcome_sha256"] == sha(score_file) and check["receipts_sha256"]==sha(fee_file) and check["verified"]==40
        by_task = defaultdict(list)
        for entry in ledger:
            by_task[entry["task"]].append(entry)
        assert list(by_task) == subjects == [r["task"] for r in report["per_task"]]
        gained, lost, divergent = [], [], []
        n, tokens = 0, 0
        roles = Counter()
        for row in report["per_task"]:
            task = row["task"]
            reference = base_per_task[task]
            assert row["full_success"] == reference["success"]
            assert row["reward"] in (0,1) and row["success"] == bool(row["reward"])
            logical = by_task[task]
            assert [r["ordinal"] for r in logical] == list(range(row["logical_calls"]))
            assert sum(r["tokens"] for r in logical) == row["logical_tokens"]
            first = row["first_difference"]
            if first is None:
                assert row["same_messages"] and row["success"]==row["full_success"]
                assert len(logical) == len(full_calls[task])
            else:
                divergent.append(task)
                j = first["ordinal"]
                assert j < len(logical) and (first["request"],first["role"]) == (logical[j]["request"],logical[j]["role"])
                previous = full_calls[task][j] if j<len(full_calls[task]) else {}
                assert (first["reference_request"],first["reference_role"]) == (previous.get("request"),previous.get("role"))
                assert (first["request"],first["role"]) != (first["reference_request"],first["reference_role"])
            fresh = []
            for entry in logical:
                j = entry["ordinal"]
                assert entry["shared"] == (first is None or j < first["ordinal"])
                if entry["shared"]:
                    before = full_calls[task][j]
                    assert (entry["role"],entry["request"],entry["response"],entry["id_sha256"],entry["tokens"]) == (
                        before["role"],before["request"],before["decoded_response_sha256"],before["response_id_sha256"],
                        before["usage"]["total_tokens"])
                else:
                    assert entry["id_sha256"] not in known_ids and len(bytes.fromhex(entry["response"])) == 32
                    known_ids.add(entry["id_sha256"])
                    fresh.append(entry)
                    roles[entry["role"]] += 1
            assert len(fresh) == row["new_calls"] and sum(r["tokens"] for r in fresh) == row["new_tokens"]
            n += row["new_calls"]
            tokens += row["new_tokens"]
            if row["success"] != row["full_success"]:
                (gained if row["success"] else lost).append(task)
        assert n == report["new_calls"] == check["new_calls"] and tokens == report["new_tokens"] and dict(roles)==report["role_counts"]
        assert gained == report["removed_only"] and lost == report["full_only"] and divergent==report["diverged"]
        assert report["strict_successes"] == base["successes"] + len(gained) - len(lost)
        assert report["logical_calls"]==len(ledger) and report["logical_tokens"]==sum(r["tokens"] for r in ledger)
        results[name] = {k: report[k] for k in ("strict_successes","diverged","full_only","removed_only","new_calls","new_tokens",
                                                "logical_calls","logical_tokens","role_counts")}
        paid_calls += n
        paid_tokens += tokens
    return dict(n=len(subjects), full=base["successes"], reference_sha256=sha(cohort/"verification/AUDIT.json"),
                frozen_protocol_sha256=sha(root/"PROTOCOL_FROZEN.json"), results=results,
                distinct_new_provider_calls=paid_calls,new_reported_tokens=paid_tokens,actual_cost_cny=None)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent/"components")
    p.add_argument("--cohort",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=verify(args.root,args.cohort or args.root.parent)
    output=args.root/"COMPARISON.json"
    if args.check or output.exists():
        assert read(output)==result
    else:
        with output.open("x",encoding="utf-8",newline="\n") as stream:
            json.dump(result,stream,indent=2,sort_keys=True)
    print("Reference:",result["full"],"/40. Removals:",{k:v["strict_successes"] for k,v in result["results"].items()},
          "new provider calls:",result["distinct_new_provider_calls"],"new tokens:",result["new_reported_tokens"])
