"""Trace the first different provider reply across each chronological Telecom pair."""
import argparse
from collections import Counter
from pathlib import Path

from audit import case_directory
from compare_orders import DEFAULT_OUT, save
from continue_study import FROZEN, FULL, OUT as LEGACY, load
from order_audit import sequence
from order_trial import OUT as REORDERED


CREDIT_INSTRUCTION = "The verified line has usable data allowance after a confirmed refuel."


def quota_instruction(request):
    return any(m["role"] == "system" and CREDIT_INSTRUCTION in m["content"] for m in request["messages"])


def first_difference(learned, frozen):
    shared = 0
    for a, b in zip(learned, frozen):
        if a[2]["response_id_sha256"] != b[2]["response_id_sha256"]:
            break
        assert a[2]["request_sha256"] == b[2]["request_sha256"]
        shared += 1
    if shared == min(len(learned), len(frozen)):
        return (shared, None) if len(learned) == len(frozen) else (shared, {})
    next_learned, next_frozen = learned[shared], frozen[shared]
    left, right = (load(row[0] / "REQUEST.json") for row in (next_learned, next_frozen))
    same_request = next_learned[2]["request_sha256"] == next_frozen[2]["request_sha256"]
    return shared, dict(same_request=same_request, quota_instruction_added=quota_instruction(left) and
                        not quota_instruction(right), learned_role=next_learned[2]["role"],
                        frozen_role=next_frozen[2]["role"], fields=sorted(
                            k for k in left.keys() | right.keys() if left.get(k) != right.get(k)),
                        receipt_ids=[next_learned[2]["response_id_sha256"], next_frozen[2]["response_id_sha256"]])


def verify(out):
    results, totals = {}, {}
    for order, directory, filename in (("original", LEGACY, "PAIRS.json"),
                                       ("reordered", REORDERED, "CASES.json")):
        counts = Counter()
        records = results[order] = {}
        for row in load(directory / filename):
            controls = row[FULL], row[FROZEN]
            folders = (case_directory(row, a) if order == "original" else directory/row["case"]/a
                       for a in (FULL, FROZEN))
            paths = [sequence(f) for f in folders]
            assert all(len(p) == c["calls"] for p, c in zip(paths, controls, strict=True))
            shared, fork = first_difference(*paths)
            if fork is None:
                counts["complete_shared_path"] += 1
                continue
            kind = ("different_length_only" if not fork else "same_request_different_reply" if fork["same_request"]
                    else "different_request")
            counts[kind] += 1
            item = dict(ordinal=row["index"]+1, logical_prefix=shared, category=kind,
                        calls_delta=controls[0]["calls"]-controls[1]["calls"],
                        planner_actions=controls[0]["planner_decisions"], first_difference=fork)
            records[row["case"]] = item
            if fork:
                counts["quota_instruction_added"] += fork["quota_instruction_added"]
            if not item["planner_actions"]:
                counts["changed_reply_without_logged_planner_action"] += 1
        assert sum(counts[k] for k in ("complete_shared_path", "different_length_only",
                                     "same_request_different_reply", "different_request")) == 114
        totals[order] = counts
        print(order, dict(counts), flush=True)
    sha = save(out/"FORK_CASES_LOCAL.json", results)
    save(out/"FORK_RESULTS.json", dict(cases_sha256=sha, totals=totals, new_requests=0))
    same_request = {order: {case for case, row in values.items() if row["category"] == "same_request_different_reply"}
                    for order, values in results.items()}
    unlogged = {k: {case: row for case, row in v.items() if not row["planner_actions"]}
                for k, v in results.items()}
    no_logged_action = [{order: {k: unlogged[order][case][k] for k in ("ordinal", "calls_delta", "logical_prefix")}
                         for order in results} for case in sorted(unlogged["original"].keys() & unlogged["reordered"].keys())
                        if all(v[case]["first_difference"].get("quota_instruction_added", False)
                               for v in unlogged.values())]
    totals_by_request = {order: dict(same=sum(v[c]["calls_delta"] for c in same_request[order]),
                                     different=sum(row["calls_delta"] for c, row in v.items()
                                                   if c not in same_request[order]))
                         for order, v in results.items()}
    save(out/"FORK_STABILITY.json", dict(
        original_and_reordered_same_request_forks=len(same_request["original"] & same_request["reordered"]),
        calls_delta_by_first_fork=totals_by_request, quota_hint_without_logged_action=no_logged_action))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    verify(cli.parse_args().out)
