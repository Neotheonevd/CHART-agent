"""Measure the coverage of admitted proposals only after predictions and official scores are sealed."""
from collections import Counter
import importlib.util
from pathlib import Path
import sys
import tempfile

spec = importlib.util.spec_from_file_location("cross_format_trial", Path(__file__).with_name("experiment.py"))
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def main():
    out = exp.out
    exp.checksum("PREDICTIONS_FROZEN.json")
    assert exp.load(out/"DONE.json")["score_sha256"] == exp.sha(out/"SCORES.json")
    sys.path.insert(0, str(exp.rv.HERE.parent/"who_observed_requirements_20261118"))
    import score as grading
    official, pin = grading.parser()
    rows = [r for r,_ in exp.inputs() if r["phase"] == "evaluation"]
    records = {r["case"]:r for r in exp.load(out/"PREDICTIONS.json") if r["phase"] == "evaluation"}
    scores = exp.load(out/"SCORES.json")
    assert pin == scores["official_scorer_sha256"]
    judged = {r["case"]:r["arms"] for r in scores["per_case"]}
    sources = {r["case"]:r for r in exp.load(exp.b.B.FACTS/"COHORT.json")}
    truth = {}
    for row in rows:
        case = row["case"]
        assert exp.sha(sources[case]["source"]) == sources[case]["source_sha256"]
        truth[case] = tuple(official.read_actual_data(sources[case]["source"]))
    results = {}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for arm in ("full", "fixed_planning", "strict_coordinates", "first_only"):
            stats, improved, missed = Counter(), [], []
            parsed = {}
            for view in exp.policy.VIEWS:
                offered = {}
                for cid, r in records.items():
                    note = next((v for v in r["arms"][arm]["reads"] if v["view"] == view), {})
                    pair = note.get("selected")
                    offered[cid] = dict(agent=pair[0], step=pair[1]) if pair else None
                parsed[view] = grading.exported(official, Path(scratch), arm+"_"+view, rows, offered)
            for cid, r in records.items():
                parent_hit = judged[cid]["retained80"]["joint"]
                alternatives = set()
                for view in exp.policy.VIEWS:
                    pred = parsed[view][cid]
                    if not pred:
                        continue
                    pair = (pred["predicted_agent"], pred["predicted_step"])
                    if pair != (r["base"]["agent"], str(r["base"]["step"])):
                        alternatives.add(pair)
                stats["with_alternative"] += bool(alternatives)
                if not parent_hit and truth[cid] in alternatives:
                    improved.append(cid)
                    if not judged[cid][arm]["joint"]:
                        missed.append(cid)
                stats["retained80_misses"] += not parent_hit
                stats["eligible_cases_with_any_charged_view"] += any("request" in v for v in r["arms"][arm]["reads"])
            results[arm] = dict(**stats, recoverable_parent_misses=len(improved),
                    correct_alternative_missed_by_selection=len(missed),
                    recoverable_cases=improved, missed_cases=missed)
    exp.save(out/"COVERAGE_AFTER_SCORING.json", dict(after_score_only=True, result=results, n=len(rows),
             scorer_sha256=pin, score_sha256=exp.sha(out/"SCORES.json"), script_sha256=exp.sha(Path(__file__))))
    for arm, r in results.items():
        print(arm, {k:v for k,v in r.items() if not isinstance(v,list)})


if __name__ == "__main__":
    main()
