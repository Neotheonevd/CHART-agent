"""Post-score analysis of how much already differs between the two prospective draws before review."""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path

from trace_banks import KIT, OUT, load, seal, sha
from grading import grade_decisions, paired


def analyze():
    rows = load(KIT / "inputs/cohort.json")
    details = {}
    with TemporaryDirectory(dir=OUT) as temp:
        for draw in ("newA", "newB"):
            dirname = OUT / draw
            verdicts = load(dirname / "SCORES.json")
            assert verdicts["source_frozen_sha256"] == sha(dirname / "FROZEN.json")
            assert load(dirname / "FROZEN.json")["predictions_sha256"] == sha(dirname / "PREDICTIONS.json")
            observations = load(dirname / "observations.json")
            predictions = {r["case"]:r for r in load(dirname / "PREDICTIONS.json")}
            seed = {c:r["stages"]["seed"] for c,r in observations.items()}
            seed_folder = Path(temp) / draw
            seed_folder.mkdir()
            seal(seed_folder / "predictions.json", [dict(case=r["case"],decision=seed[r["case"]]) for r in rows])
            initial = grade_decisions(KIT, seed_folder, rows, seed)
            control = load(dirname / "scoring/control/scores.json")
            full = load(dirname / "scoring/full/scores.json")
            details[draw] = dict(predictions=predictions, seed=seed, initial=initial, control=control, full=full)
    stages = {stage:paired(rows,details["newA"][stage],details["newB"][stage])["official_text"]
              for stage in ("initial","control","full")}
    transitions = {}
    for draw, v in details.items():
        transitions[draw] = dict(seed=v["initial"]["groups"]["all"],
                                 original_review=paired(rows,v["initial"],v["control"])["official_text"],
                                 full_review=paired(rows,v["initial"],v["full"])["official_text"])
    counts = Counter()
    cases = []
    a, b = details.values()
    for r in rows:
        c = r["case"]
        fees_a, fees_b = a["predictions"][c]["charges"], b["predictions"][c]["charges"]
        assert fees_a[0]["stage"] == fees_b[0]["stage"] == "seed" and fees_a[0]["request"] == fees_b[0]["request"]
        same_seed = a["seed"][c] == b["seed"][c]
        same_control = a["predictions"][c]["arms"]["control"]["decision"] == b["predictions"][c]["arms"]["control"]["decision"]
        same_full = a["predictions"][c]["arms"]["full"]["decision"] == b["predictions"][c]["arms"]["full"]["decision"]
        same_path = [(f["stage"], f["request"]) for f in fees_a] == [(f["stage"], f["request"]) for f in fees_b]
        counts.update(dict(identical_seed_request=1,same_seed_coordinate=int(same_seed),same_control_coordinate=int(same_control),
                           same_full_coordinate=int(same_full),same_request_path=int(same_path),
                           same_seed_different_control=int(same_seed and not same_control)))
        cases.append(dict(case=c,same_seed=same_seed,same_control=same_control,same_full=same_full,same_request_path=same_path))
    result = dict(scope="Post-score description; the paired intervention and decision criterion were locked earlier.",
                  counts=dict(counts),n=len(rows),within_draw=transitions,between_draw_B_vs_A=stages, per_case=cases)
    seal(OUT / "DRAW_COMPARISON.json", result)
    print(dict(counts), [(k,v["seed"]["official_text"]["joint"]) for k,v in transitions.items()])


if __name__=="__main__":
    analyze()
