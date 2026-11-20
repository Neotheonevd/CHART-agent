"""Cross-check aggregate study counts without access to logs, labels, or a model service."""
import json
import math
from pathlib import Path
import sys


def check_leaves(value):
    if isinstance(value, dict):
        for entry in value.values():
            check_leaves(entry)
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("The aggregate file contains a non-numeric value")


def verify(data):
    check_leaves(data)
    native = data["native"]
    singles = native["groups"]["all_single"]
    joint = native["groups"]["all_joint"]
    assert singles["n"] == 252 and joint["n"] == 126
    for group in native["groups"].values():
        for row in group["scores"].values():
            assert 0 <= row["first"] <= row["final"] <= group["n"]
    for metric, tally in native["paired"].items():
        gains = singles["scores"]["trained"][metric] - singles["scores"]["hand"][metric]
        assert gains == tally["wins"] - tally["losses"]
    for mode in ("hand", "mirror", "ordered"):
        assert not any(native["recoding"][mode].values())
    assert native["cv_n"] >= max(native["cv_first"].values())
    for draw in data["who"].values():
        table, stages = draw["scores"]["all"], draw["stages"]
        n = table["default"]["n"]
        assert n == 184 and sum(s["n"] for s in stages.values()) == n
        for row in table.values():
            assert row["n"] == n and 0 <= row["joint"] <= min(row["agent"], row["step"]) <= n
        for comparator, tally in draw["paired"].items():
            assert tally["wins"] - tally["losses"] == table["learned"]["joint"] - table[comparator]["joint"]
        assert stages["b_only"]["changed"] == draw["paired"]["default"]["wins"]
        assert stages["a_only"]["changed"] == draw["paired"]["default"]["losses"]
        assert sum(s["changed"] for s in stages.values()) == draw["activity"]["switch_learned"]
    for draw in data["trail"].values():
        table, stages = draw["scores"]["all"], draw["stages"]
        floor, learned, alternative = (table[k] for k in ("default", "learned", "always_alternative"))
        assert sum(s["n"] for s in stages.values()) == draw["activity"]["plans"] == 117
        assert len({row["tp"] + row["fn"] for row in table.values()}) == 1
        for metric, category in (("tp", "true_addition"), ("fp", "false_addition")):
            assert alternative[metric] - floor[metric] == stages[category]["n"]
            assert learned[metric] - floor[metric] == stages[category]["changed"]
        assert learned["tp"] + learned["fp"] - floor["tp"] - floor["fp"] == draw["activity"]["switch_learned"]
    for benchmark in ("who", "trail"):
        audit = data["source_audit"][benchmark]
        assert 0 <= audit["bound_literal_answers"] <= audit["checked_wire_reads"]
        assert audit["case_draws"] == sum(d["activity"]["plans"] for d in data[benchmark].values())
    meters = data["meters"].values()
    assert all(m["prompt_tokens"] + m["completion_tokens"] == m["total_tokens"] for m in meters)
    assert sum(m["complete"] for m in meters) == data["accounting"]["unique_new_ids"]
    assert data["accounting"]["historical_valid"] <= data["accounting"]["historical_prefix_slots"]
    return sum(m["total_tokens"] for m in meters)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("NUMERIC_TOTALS.json")
    total = verify(json.loads(path.read_bytes()))
    print(f"Verified native repair counts, paired gains, error nominations and {total:,} metered tokens.")
