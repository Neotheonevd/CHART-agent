"""Count how the frozen reader allocates its limited paired checks using the published coordinates."""
import argparse
from collections import Counter
from pathlib import Path
import sys


def audit(release):
    sys.path.insert(0, str(release / "scripts"))
    from front import native, protocol
    from indexed_portable import read, sha
    from verify_study import decode
    protocol(release)
    frozen = read(release / "FROZEN.json")
    assert sha(release / "EVIDENCE_COORDINATES.json") == frozen["EVIDENCE_COORDINATES.json"]
    cohorts = decode(read(release / "EVIDENCE_COORDINATES.json"))
    counts = {}
    for draw, cohort in cohorts.items():
        totals = Counter()
        for record in cohort.values():
            agenda = record["agendas"]["schema"]
            remaining = native.MAX_REQUESTS
            reserved = 0
            cap_exclusions = 0
            for candidate, relation, queries in agenda["observables"]:
                available = queries[:remaining]
                remaining -= len(available)
                if relation is None:
                    continue
                totals["bound_comparisons"] += 1
                endpoints = set(agenda["edges"][relation][:2])
                if (candidate not in endpoints or len(available) != 2
                        or {query[0] for query in available} != endpoints):
                    totals["missing_endpoint_or_query_slot"] += 1
                elif reserved < native.MAX_PAIRED_TESTS:
                    reserved += 1
                else:
                    cap_exclusions += 1
            required = record["details"]["schema_peer"]["edits"]["required"]
            paired_items = sum(other is not None for other in required)
            assert all(other is None or required[other] == index for index, other in enumerate(required))
            assert paired_items % 2 == 0 and paired_items <= 2 * reserved
            totals.update(traces=1, reserved_pairs=reserved, completed_pairs=paired_items // 2,
                          reserved_without_usable_pair=reserved - paired_items // 2,
                          eligible_beyond_cap=cap_exclusions, traces_with_cap_exclusions=int(cap_exclusions > 0))
        assert totals["bound_comparisons"] == (totals["missing_endpoint_or_query_slot"]
                + totals["eligible_beyond_cap"] + totals["reserved_pairs"])
        counts[draw] = dict(totals)
    return counts


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    print(json.dumps(audit(args.release), indent=2))
