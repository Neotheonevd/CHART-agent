"""Independently verify the category transfer score with the pinned official evaluator."""
import argparse
from hashlib import sha256
from pathlib import Path

from category_transfer import TEST, digest, pairs, read, save


def audit(output):
    import run_study as study
    import grade_open

    manifest = read(output / "INPUTS.json")
    prediction_file = output / "PREDICTIONS.json"
    forecast = read(prediction_file)
    result = read(output / "RESULTS.json")
    assert result["predictions_sha256"] == digest(prediction_file)
    assert forecast["input_sha256"] == digest(output / "INPUTS.json")
    front, traces, _ = study.target_inputs.trail_context()
    metadata = read(study.io.TRAIL / "SCORING_INPUTS.json")
    labels = metadata["categories"]
    assert labels == manifest["categories"]
    index = {info["blob"]: key for key, info in metadata["labels"].items()}
    restored = {draw: {} for draw in TEST}
    for ref, case in forecast["predictions"].items():
        original = index[ref]
        raw = front.events_for(study.io.RAW_TRAIL, traces[original])
        spans = {sha256(e["span_id"].encode()).hexdigest()[:24]: e["span_id"] for e in raw}
        assert len(spans) == len(raw)
        for draw in TEST:
            floor = pairs(manifest["cases"][ref]["draws"][draw]["floor"])
            restored[draw][original] = {
                mode: sorted((spans[s], labels[k]) for s, k in (floor | pairs(choice["added"])))
                for mode, choice in case[draw].items()
            }

    # This helper names the first archive M to look up the common 77-case split.
    historical_names = dict(zip(TEST, ("M", "N"), strict=True))
    grades, groups, _ = grade_open.trail_grades({historical_names[k]: v for k, v in restored.items()})
    assert set(groups["all"]) == set(groups["confirm"]) == set(restored["O"]) == set(restored["P"])
    summary = grade_open.counts("trail", grades, groups)
    audit = {}
    for draw in TEST:
        values = summary[historical_names[draw]]["confirm"]
        audit[draw] = values
        assert len(grades[historical_names[draw]]) == 77
        for mode, scores in values.items():
            assert all(result["scores"][draw][mode][k] == v for k, v in scores.items() if k != "location")
            assert scores["location"] == values["blind"]["location"]
    source_scores = read(study.OUT / "fresh_full/offline_recovery_20261123/full/FRESH_RESULTS.json")
    for d in TEST:
        assert source_scores["scores"][d]["confirm"]["blind3"] == audit[d]["blind"]
    seal = save(output / "OFFICIAL_CHECK.json", dict(predictions_sha256=digest(prediction_file),
                results_sha256=digest(output / "RESULTS.json"), scorer_git_blob=metadata["official_scorer_blob"],
                cases_per_draw=77, rows_checked=77*2*3, official=audit))
    print("Official TRAIL verification", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
