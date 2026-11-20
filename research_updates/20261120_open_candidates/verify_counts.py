"""Reconcile the released grouped counts without a model, benchmark labels or access to case data."""
import json
import math
from pathlib import Path
import sys


def numeric_only(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            numeric_only(value)
    elif type(obj) not in (float, int) or not math.isfinite(obj):
        raise ValueError("Expected a finite numeric summary")


def verify(data):
    numeric_only(data)
    native = data["native"]["groups"]
    partitions = ("single_none", "single_one", "dual_none", "dual_one", "dual_two")
    assert native["all"]["n"] == 3528 == sum(native[g]["n"] for g in partitions)
    for m, row in native["all"]["methods"].items():
        for field in ("first", "final", "writes"):
            assert row[field] == sum(native[g]["methods"][m][field] for g in partitions)
        assert 0 <= row["first"] <= row["final"] <= 3528
    baseline = data["native"]["manual"]["all"]["trained_replay"]
    assert all(baseline[k] == native["all"]["methods"]["trained"][k] for k in ("first", "final", "writes"))
    fresh, tokens = 0, 0
    for b in ("who", "trail"):
        for d, group in data[b].items():
            results = group["groups"]["all"]
            n = 184 if b == "who" else 117
            diag = group["mechanism"]
            assert diag["n"] == n == results["trained"]["n"]
            assert diag["new_correct_used"] + diag["outside_false"] == diag["outside_used"]
            assert diag["uncovered_chosen"] <= diag["uncovered_found"] <= diag["none_correct"] <= n
            if b == "who":
                for mode, pair in group["paired"].items():
                    assert results["trained"]["joint"]-results[mode]["joint"] == pair["wins"]-pair["losses"]
                assert diag["outside_rescued"] <= diag["new_correct_used"] <= diag["new_correct"]
            else:
                assert len({r["tp"] + r["fn"] for r in results.values()}) == 1
                assert all(results[m]["tp"] >= results["baseline"]["tp"] for m in ("trained", "never", "always"))
                assert results["trained"]["fp"] - results["baseline"]["fp"] >= diag["outside_false"]
            for m in group["accounting"].values():
                assert m["complete"] + m["unknown"] + m["cap"] == n
                assert m["total_tokens"] == m["prompt_tokens"] + m["completion_tokens"]
                fresh += m["complete"]
                tokens += m["total_tokens"]
        assert data["source"][b]["wire_bodies"] >= data["source"][b]["matched_payload_pairs"] * 2
        assert data["source"][b]["case_draws"] == sum(g["mechanism"]["n"] for g in data[b].values())
    assert fresh == data["accounting"]["unique_new"]
    for b, groups in data["recovery"].items():
        expected = 184 if b == "who" else 117
        for group in groups.values():
            assert all(row["valid"] + row["restored"] + row["other_envelope"] == expected
                       for row in group["activity"].values())
    additional = 0
    for group in data["fresh"].values():
        values = group["groups"]["all"]
        for arm, activity in group["activity"].items():
            assert activity["n"] == 117
            assert activity["chosen"] == activity["chosen_correct"] + activity["chosen_false"]
            assert activity["chosen_correct"] <= activity["proposed_correct"] <= activity["proposed"]
            assert values[arm+"_proposed"]["tp"] - values["floor"]["tp"] == activity["proposed_correct"]
            row = group["accounting"][arm]
            assert row["complete"] + row["cap"] + row["unknown"] == 117
            assert row["prompt_tokens"] + row["completion_tokens"] == row["total_tokens"]
            additional += row["complete"]
            tokens += row["total_tokens"]
    assert additional == data["accounting"]["followup_unique_new"]
    fresh += additional
    return fresh, tokens


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("NUMERIC_TOTALS.json")
    fresh, tokens = verify(json.loads(path.read_bytes()))
    print(f"Verified matched comparisons, native partitions, {fresh:,} new replies and {tokens:,} metered tokens.")
