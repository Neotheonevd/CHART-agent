"""Grade an independently completed pipeline run against the pinned GAIA annotations."""
import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front
import pipeline
from evaluate import label_at
from indexed_portable import averages, digest, measurement, read, save, sha


def grade(release, run, labels, replay=False):
    protocol = front.protocol(release)
    rows = protocol["cases"]
    cases = [row["case"] for row in rows]
    assert read(run / "RUN_SPEC.json") == {
        "protocol": digest(protocol), "cases": cases, "draws": protocol["draws"]
    }
    area = run / ("analysis_replay" if replay else "analysis_live")
    names = ["draft", "floor", *protocol["arms"], *pipeline.ALTERNATES]
    names = list(dict.fromkeys(names))
    predictions = {}
    for draw in protocol["draws"]:
        predictions[draw] = {}
        for case in cases:
            record = read(area / "records" / draw / (case + ".json"))
            assert record["draw"] == draw and record["case"] == case
            assert set(record["predictions"]) == set(names)
            predictions[draw][case] = record["predictions"]
    # Require a complete prediction matrix before reading any annotation.
    manifest = read(release / "SCORING_INPUTS.json")
    truth = {case: label_at(labels, case, manifest)[1] for case in cases}
    excluded = manifest["syntax_repair"]["case"]
    folds = {"all": cases, **protocol["folds"], "official_unpatched_116": [
        row["case"] for row in rows if row["reference_case"] != excluded]}
    summary = {}
    for draw, predictions_by_case in predictions.items():
        summary[draw] = {}
        for fold, cohort in folds.items():
            methods = {}
            for name in names:
                values = []
                counts = Counter(tp=0, fp=0, fn=0)
                for case in cohort:
                    found = set(map(tuple, predictions_by_case[case][name]))
                    gold = truth[case]
                    values.append(measurement(gold, found))
                    counts.update(tp=len(gold & found), fp=len(found - gold), fn=len(gold - found))
                metrics = averages(values, manifest["categories"])
                methods[name] = dict(joint=metrics["location_category_joint"], precision=metrics["pair_precision"],
                                     location=metrics["location_accuracy"], category_f1=metrics["weighted_category_f1"], **counts)
            summary[draw][fold] = {"n": len(cohort), "methods": methods}
    result = dict(predictions_digest=digest(predictions), protocol_sha256=sha(release / "PROTOCOL.json"),
                  scoring_inputs_sha256=sha(release / "SCORING_INPUTS.json"), native=summary)
    dest = area / "MY_NATIVE_SCORES.json"
    if dest.exists() and read(dest) != result:
        raise ValueError(f"Existing independent scores disagree at {dest}")
    if not dest.exists():
        save(dest, result)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, required=True, help="The output directory passed to pipeline.py")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="Grade the independently reconstructed records")
    args = parser.parse_args()
    print(grade(args.release, args.out, args.labels, args.replay))
