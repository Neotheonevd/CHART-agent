"""Export and verify the quota-state audit without exposing trajectories or account data."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(rows, expected):
    orders = {row["order"] for row in rows}
    coordinates = {(r["order"], r["task"], r["step"]) for r in rows}
    assert orders == set(expected["totals"])
    assert len(coordinates) == len(rows) == 157
    assert len({r["task"] for r in rows}) == 22
    assert len({r["state"] for r in rows}) == 30
    assert expected["new_model_requests"] == 0 and expected["simulator_read_calls"] == len(rows)*2
    for order in sorted(orders):
        block = [r for r in rows if r["order"] == order]
        check = expected["totals"][order]
        assert len(block) == check["events"]
        assert Counter(r["witness_kind"] for r in block) == check["witness"]
        assert Counter(r["fresh_status"] for r in block) == check["fresh"]
        flags = {
            "exact_numeric_match": "exact_match",
            "silent_drift_keeps_credit": "stale_credit",
            "exhausted_read_cancels_credit": "cancelled",
        }
        for key, flag in flags.items():
            assert all(type(row[flag]) is bool for row in block)
            assert sum(row[flag] for row in block) == check[key]
    print(f"Verified {len(rows)} observed decisions across 22 task IDs and 30 simulator states.")


def export(source, dest):
    path = source / "EVENTS_LOCAL.json"
    expected = read(source / "RESULTS.json")
    assert sha256(path.read_bytes()).hexdigest() == expected["details_sha256"]
    raw = read(path)
    tasks = {case: i for i, case in enumerate(sorted({r["case"] for r in raw}), 1)}
    states = {state: i for i, state in enumerate(sorted({tuple(r["state_sha256"]) for r in raw}), 1)}
    public = [dict(order=r["order"], task=tasks[r["case"]], step=r["native_step"],
                   state=states[tuple(r["state_sha256"])], witness_kind=r["witness_kind"], fresh_status=r["fresh_status"],
                   exact_match=all(r["same_fields"].values()), stale_credit=r["reused_without_new_observation"],
                   cancelled=r["cancelled_after_exhausted_receipt"]) for r in raw]
    verify(public, expected)
    encoded = (json.dumps(public, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode()
    if dest.exists():
        assert dest.read_bytes() == encoded
    else:
        with dest.open("xb") as target:
            target.write(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    portable = args.source / "MEASUREMENTS.json"
    if args.export:
        export(args.source, portable)
    else:
        verify(read(portable), read(args.source / "RESULTS.json"))
