"""Compare sealed GAIA predictions, including incorrect pairs hidden by joint recall."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


CANDIDATE = "trail_pair_schema117_20261117_01"
BASELINE = "trail_collaborator117_20261117_01"
LABEL_RUN = "trail_official_raw_full148_merged_20261116_01"


def load(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_cases(rows):
    result = {row["case"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case in frozen artifact")
    return result


def audit(root):
    sys.path.insert(0, str(root / "src/trail_full148_20261116"))
    from common import official_categories, official_functions

    metrics = official_functions(["normalize_category", "calculate_metrics"])["calculate_metrics"]
    categories = official_categories()
    candidate = root / "runs" / CANDIDATE
    baseline = root / "runs" / BASELINE
    labels = root / "runs" / LABEL_RUN / "scoring_labels"
    scores = load(candidate / "SCORES.json")
    baseline_scores = load(baseline / "SCORES.json")
    paths = [d / name for d in (candidate, baseline)
             for name in ("PREDICTIONS.json", "SCORES.json", "COHORT.json", "FROZEN.json")]
    paths.extend([labels / "ACQUISITION_COMPLETE.json", labels / "SYNTAX_NORMALIZATION.json"])
    for directory, expected in ((candidate, scores["prediction_sha256"]),
                                (baseline, scores["parent_prediction_sha256"])):
        seal = load(directory / "FROZEN.json")
        if sha256(directory / "PREDICTIONS.json") != expected or seal["PREDICTIONS.json"] != expected:
            raise ValueError(f"Prediction digest mismatch in {directory.name}")

    cohort = index_cases(load(candidate / "COHORT.json"))
    base_cohort = index_cases(load(baseline / "COHORT.json"))
    after = load(candidate / "PREDICTIONS.json")
    before = load(baseline / "PREDICTIONS.json")
    scored = index_cases(scores["per_case"])
    base_scored = index_cases(baseline_scores["per_case"])
    if len(cohort) != 117 or any(set(rows) != set(cohort)
                                 for rows in (base_cohort, before, after, scored, base_scored)):
        raise ValueError("Paired GAIA cohort mismatch")
    label_pins = index_cases(load(labels / "ACQUISITION_COMPLETE.json")["files"])
    normalization = load(labels / "SYNTAX_NORMALIZATION.json")
    totals = Counter()
    deltas = []
    per_case = []
    for case, row in cohort.items():
        if any(row[key] != base_cohort[case][key] for key in ("reference_case", "input_sha256", "domain")):
            raise ValueError(f"Different trajectory for {case}")
        ref = row["reference_case"]
        source = labels / (ref + ".json")
        if sha256(source) != label_pins[ref]["sha256"]:
            raise ValueError(f"Label digest mismatch for {case}")
        if ref == normalization["case"]:
            raw = source.read_bytes()
            offset = normalization["deleted_byte_index"]
            source = labels / normalization["effective_relative_path"].replace("\\", "/")
            if raw[offset:offset + 1] != b"," or source.read_bytes() != raw[:offset] + raw[offset + 1:]:
                raise ValueError("Unexpected annotation normalization")
        gold = load(source)
        pairs = {}
        for arm, archive, expected in (("before", before, base_scored), ("after", after, scored)):
            prediction = archive[case]["full"]["prediction"]
            result = metrics(gold, prediction, categories)
            # The upstream scorer pairs all locations with nonempty normalized categories in order.
            gold_pairs = set(zip((e.get("location", "") for e in gold["errors"]), result["gt_categories"]))
            predicted = set(zip((e.get("location", "") for e in prediction["errors"]), result["gen_categories"]))
            joint = Fraction(len(gold_pairs & predicted), len(gold_pairs)) if gold_pairs else Fraction(0)
            if (float(joint) != result["joint_accuracy"]
                    or result["joint_accuracy"] != expected[case]["full"]["joint"]):
                raise ValueError(f"Joint differs from official frozen score for {case}/{arm}")
            pairs[arm] = predicted

        added = pairs["after"] - pairs["before"]
        removed = pairs["before"] - pairs["after"]
        gained, lost = len(added & gold_pairs), len(removed & gold_pairs)
        delta = Fraction(gained - lost, len(gold_pairs)) if gold_pairs else Fraction(0)
        counts = dict(added_correct=gained, added_unmatched=len(added) - gained,
                      removed_correct=lost, removed_unmatched=len(removed) - lost)
        totals.update(counts)
        deltas.append(delta)
        per_case.append(dict(case=case, gold_pairs=len(gold_pairs), **counts))

    n = len(deltas)
    net = sum(deltas)
    candidate_joint = scores["scores"]["full"]["location_category_joint"]
    baseline_joint = baseline_scores["scores"]["full"]["location_category_joint"]
    if not math.isclose(float(net / n), candidate_joint - baseline_joint, abs_tol=1e-12):
        raise ValueError("Paired mean differs from reported aggregate")
    leave_one_out = [(net - delta) / (n - 1) for delta in deltas]
    return dict(
        benchmark="TRAIL-GAIA", n=n, new_api_calls=0,
        evidence="Post-scoring paired development diagnostic on fixed reported trajectories.",
        baseline_joint=baseline_joint, candidate_joint=candidate_joint,
        mean_delta_percentage_points=float(100 * net / n),
        paired_cases=dict(wins=sum(d > 0 for d in deltas), ties=deltas.count(0),
                          losses=sum(d < 0 for d in deltas)),
        cases_changing_reported_pairs=sum(any(row[k] for k in totals) for row in per_case),
        unique_pair_changes_within_trajectories=dict(totals),
        leave_one_trace_out=dict(min_delta_pp=float(100 * min(leave_one_out)),
                                 max_delta_pp=float(100 * max(leave_one_out)),
                                 omissions_erasing_gain=[r["case"] for r, d in zip(per_case, leave_one_out) if d == 0]),
        input_sha256={p.relative_to(root).as_posix(): sha256(p) for p in paths},
        per_case=per_case,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.project_root.resolve())
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_bytes() != encoded:
        raise FileExistsError(f"Refusing to replace an existing different audit at {args.output}")
    if not args.output.exists():
        args.output.write_bytes(encoded)
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_case", "input_sha256")}))
