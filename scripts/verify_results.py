"""Recalculate the CHART paper's headline scores from the released evidence."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_bytes())


def who_when(spec):
    kit = ROOT / "src/who_when"
    sys.path.insert(0, str(kit))
    from grading import grade_decisions

    predictions = read(spec["results"])
    cohort = read("src/who_when/inputs/cohort.json")
    if predictions.keys() != {row["case"] for row in cohort}:
        raise ValueError("Who&When prediction IDs differ from the frozen cohort")
    with TemporaryDirectory(prefix="chart-results-") as scratch:
        path = Path(scratch)
        (path / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
        summary = grade_decisions(kit, path, cohort, predictions)["groups"]["all"]
    official = summary["official_text"]
    return {"n": summary["n"], "official_agent": official["agent"], "official_step": official["step"],
            "official_joint": official["joint"], "structured_joint": summary["structured_exact"]["joint"]}


def telecom(spec):
    rewards = read(spec["results"])
    case_ids = [set(arm) for arm in rewards.values()]
    if any(ids != case_ids[0] for ids in case_ids[1:]):
        raise ValueError("Telecom methods must have the same task IDs")
    common = set.intersection(*({case for case, reward in arm.items() if reward is not None}
                                for arm in rewards.values()))
    return {method: [len(arm), sum(value is not None for value in arm.values()),
                     sum(value == 1 for value in arm.values()), sum(arm[case] == 1 for case in common)]
            for method, arm in rewards.items()}


def trail_gaia(spec):
    sys.path.insert(0, str(ROOT / "src/v28_upgrade"))
    from v28_rsi.trail_native import summarize_native

    traces = read(spec["results"])
    keys = ("location_accuracy", "weighted_category_f1", "location_category_joint")
    summary = {}
    for method in spec["expected"]:
        scores = summarize_native([trace[method] for trace in traces.values()])
        summary[method] = [scores["n"], *(round(100 * scores[key], 2) for key in keys)]
    return summary


def main():
    config = read("configs/benchmarks.json")
    for verify in (who_when, telecom, trail_gaia):
        name = verify.__name__
        actual = verify(config[name])
        if actual != config[name]["expected"]:
            raise ValueError(f"{name} results differ from the paper: {actual}")
        print(f"{name}: {json.dumps(actual, sort_keys=True)}")


if __name__ == "__main__":
    main()
