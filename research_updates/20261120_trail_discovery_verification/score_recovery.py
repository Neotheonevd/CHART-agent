"""Score the sealed O/P replay, then independently rescore its portable predictions."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import recover_fresh as recovery
from recover_fresh import check, full, io


class PortableReport:
    def __init__(self, coordinates, results):
        self.files = {"PREDICTION_COORDS.json": coordinates, "NUMERIC.json": results}

    def __truediv__(self, name):
        return self.files[name]


def committed_seal(dest):
    commitment = io.read(dest / "PRESCORE_REMOTE.json")
    seal = io.read(dest / "RECOVERY_SEAL.json")
    check(commitment["branch"] == "codex/trail-raw148-research-20261116" and
          commitment["repository"] == "Neotheonevd/corex-rsi" and
          commitment["sha256"] == io.sha(dest / "RECOVERY_SEAL.json"), "Remote prescore commitment")
    check(seal["prediction_and_usage_seal"] == io.sha(dest / "FRESH_SEALED.json"), "Original prediction seal")
    for name, digest in seal["cases"].items():
        draw, case = name.split("/")
        check(io.sha(dest / "replay" / draw / "cases" / (case + ".json")) == digest, name)
    check(len(seal["cases"]) == 234, "Expected 117 traces in each draw")
    return commitment


def grade(dest):
    commitment = committed_seal(dest)
    # Delay loading the graders until the published, locally verified seal is available.
    import fresh_grade
    from fresh_grade import scoring
    import verify_public

    full.OUT = recovery.Paths(dest, score_replay=True)
    fresh_grade.grade(dest)
    result_path = dest / "FRESH_RESULTS.json"
    coord_path = dest / "FRESH_COORDS.json"
    verify_public.check(PortableReport(coord_path, result_path), scoring.TRUTH)

    front, rows, _ = full.base.target_inputs.trail_context()
    protocol = front.protocol(io.TRAIL)
    order = [row["case"] for row in protocol["cases"]]
    packet = io.read(coord_path)
    scores = io.read(result_path)
    full_cases = io.read(dest / "FRESH_CASES.json")
    from score_full import geometry
    from location_protocol import mapped_pairs

    mapped_coords, comparisons, triggers = [], {}, {}
    controls = ("peer", "blind3", "direct", "graph", "positive_only", "no_veto", "no_priority", "unbound",
                "sauron_native", "sauron_seven")
    for c, doc in zip(order, packet["cases"], strict=True):
        events = front.events_for(io.RAW_TRAIL, rows[c])
        shape = geometry(events)
        scaled = {}
        comparisons[c], triggers[c] = {}, {}
        for draw, case in full_cases[c].items():
            pred = case["outputs"]
            metrics = case["official"]
            scaled[draw] = {
                arm: [[loc, packet["categories"].index(cat)] for loc, cat in mapped_pairs(values, shape, events)[0]]
                for arm, values in pred.items()
            }
            comparisons[c][draw] = {}
            for arm in controls:
                delta = {metric: metrics["challenge"][metric] - metrics[arm][metric]
                         for metric in ("joint", "precision", "fp")}
                joint = delta["joint"]
                comparisons[c][draw][arm] = dict(delta=delta, joint=("win" if joint > 1e-12 else
                                                                    "loss" if joint < -1e-12 else "tie"))
            audit = io.read(dest / "audit" / draw / (c + ".json"))
            triggers[c][draw] = dict(eligible=case["eligible"], ablations=case["mechanism"],
                                     incoming=case["incoming"], native_requests=audit["calls"],
                                     tail_requests=io.read(dest / "replay" / draw / "cases" / (c + ".json"))["tail"])
        mapped_coords.append(fresh_grade.main.encode_case(doc["label_blob"], doc["phase"], scaled))
    mapped_path = dest / "FRESH_MAPPED_COORDS.json"
    mapped_result = dest / "FRESH_MAPPED_RESULTS.json"
    io.save(mapped_path, {**packet, "cases": mapped_coords})
    io.save(mapped_result, {"scores": scores["mapped_scores"]})
    verify_public.check(PortableReport(mapped_path, mapped_result), scoring.TRUTH)

    win_loss = {draw: {arm: Counter(trial[draw][arm]["joint"] for trial in comparisons.values())
                        for arm in controls} for draw in full.DRAWS}
    for draw in full.DRAWS:
        for arm, detail in scores["comparisons"]["all"].items():
            reference = detail["joint"]["draws"][draw]
            check((win_loss[draw][arm]["win"], win_loss[draw][arm]["loss"]) ==
                  (reference["wins"], reference["losses"]), (draw, arm))
    io.save(dest / "PAIRED_CASES.json", dict(comparisons=comparisons, triggers=triggers, totals=win_loss))
    outputs = (result_path, coord_path, mapped_path, mapped_result, dest / "PAIRED_CASES.json")
    digest = io.save(dest / "INDEPENDENT_SCORE_CHECK.json", dict(
        prescore_commit=commitment["revision"], recovery_seal=commitment["sha256"],
        draws=list(full.DRAWS), cohort=len(order), audited_original_span_rows=sum(
            len(group) for draw in scores["scores"].values() for group in draw.values()),
        audited_mapped_rows=sum(len(group) for draw in scores["mapped_scores"].values() for group in draw.values()),
        outputs={f.name: io.sha(f) for f in outputs}, scorer=io.sha(scoring.SCORER),
        independent_recomputation=io.sha(Path(verify_public.__file__))))
    print("Independent check", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=recovery.DEFAULT)
    args = parser.parse_args()
    sys.addaudithook(recovery.no_network)
    grade(args.dest.resolve())
