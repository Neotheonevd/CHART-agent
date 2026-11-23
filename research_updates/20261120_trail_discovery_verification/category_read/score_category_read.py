"""Score the sealed O/P category reread on original TRAIL locations."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
import sys

import run_category_read as trial
from run_category_read import archive, base, io


CONTRASTS = (("open", "closed"), ("open", "blind3"), ("open", "challenge"), ("open", "peer"),
             ("open", "no_exclusion"), ("open", "no_binding"), ("open", "no_drop"))


def interval(values):
    rng = Random(20261123)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n))/n for _ in range(10_000))
    return [100*draws[249], 100*draws[9749]]


def paired(by_draw):
    comparisons = {}
    ordered = trial.cohort()
    for mode, control in CONTRASTS:
        contrasts = {}
        for d, cases in by_draw.items():
            values = [cases[c][mode]["joint"] - cases[c][control]["joint"] for c in ordered]
            scores = Counter("win" if v > 0 else ("loss" if v < 0 else "tie") for v in values)
            contrasts[d] = dict(scores, difference_pp=100*sum(values)/len(values))
        averaged = [sum(cases[c][mode]["joint"]-cases[c][control]["joint"] for cases in by_draw.values())/2
                    for c in ordered]
        comparisons[f"{mode}_vs_{control}"] = dict(draws=contrasts, mean_pp=100*sum(averaged)/len(averaged),
                                                    ci95_pp=interval(averaged))
    return comparisons


def score(dest):
    seal = io.read(dest / "SEALED.json")
    if not seal["calls"].get("complete"):
        raise ValueError("All new requests failed. Fallback outputs cannot evaluate the category intervention.")
    commitment = io.read(dest / "REMOTE_PRESCORE.json")
    assert commitment["sha256"] == io.sha(dest / "SEALED.json")
    assert len(commitment["commit"]) == 40
    assert seal["registration_sha256"] == io.sha(dest / "REGISTRATION.json")
    assert set(seal["case_results"]) == set(archive.DRAWS)
    import grade_open
    import score_transfer

    native_names = dict(zip(archive.DRAWS, ("M", "N"), strict=True))
    packet = {native_names[d]: {c: row["outputs"] for c, row in cases.items()}
              for d, cases in seal["case_results"].items()}
    grades, groups, _ = grade_open.trail_grades(packet)
    ordered = trial.cohort()
    assert all(set(cases) == set(groups["all"]) == set(groups["confirm"]) == set(ordered)
               for cases in grades.values())
    baseline = io.read(trial.recovery.DEFAULT / "FRESH_RESULTS.json")["scores"]
    summaries = grade_open.counts("trail", grades, {"confirm": ordered})
    totals = {d: summaries[k]["confirm"] for d, k in native_names.items()}
    for d in archive.DRAWS:
        assert all(totals[d][k] == baseline[d]["confirm"][k] for k in ("peer", "challenge", "blind3"))
    mapped_grades = {d: grades[k] for d, k in native_names.items()}
    comparisons = paired(mapped_grades)
    promoted = (comparisons["open_vs_closed"]["ci95_pp"][0] > 0 and
                all(a["open"]["joint"] > a["closed"]["joint"]
                    and a["open"]["precision"] >= a["closed"]["precision"]
                    and a["open"]["fp"] <= a["closed"]["fp"] for a in totals.values()))

    metadata = io.read(io.TRAIL / "SCORING_INPUTS.json")
    sys.path.insert(0, str(io.TRAIL / "scripts"))
    from evaluate import label_at
    implementation = {d: {mode: Counter() for mode in totals[d]} for d in archive.DRAWS}
    costs = {d: {a: Counter() for a in trial.ARMS} for d in archive.DRAWS}
    details = {}
    for c in ordered:
        _, gold = label_at(score_transfer.TRUTH, c, metadata)
        for d in archive.DRAWS:
            row = seal["case_results"][d][c]
            recorded = dict(receipts=row["meters"], changes={}, contrasts={}, status=row["status"])
            details.setdefault(c, {})[d] = recorded
            for arm, meter in row["meters"].items():
                costs[d][arm][meter["status"]] += 1
                costs[d][arm]["tokens" if meter["status"] == "complete" else "reserved"] += meter["debit"]
            for mode, values in row["outputs"].items():
                predicted = set(map(tuple, values))
                tp = len(predicted & gold)
                # Recalculate the native joint and location and check case-level precision.
                hit = len({p[0] for p in predicted} & {p[0] for p in gold})
                seen = len({p[0] for p in gold})
                observed = mapped_grades[d][c][mode]
                assert (tp, len(predicted)-tp, len(gold)-tp) == (observed["tp"], observed["fp"], observed["fn"])
                assert observed["joint"] == (tp/len(gold) if gold else 0)
                assert observed["location"] == (hit/seen if seen else 0)
                assert observed["precision"] == (tp/len(predicted) if predicted else 0)
                actual = []
                for edit in row["edits"].get(mode, []):
                    before = tuple(edit["before"])
                    after = tuple(edit["after"]) if edit["after"] else None
                    effect = dict(before=before, after=after, old_correct=before in gold, new_correct=after in gold)
                    actual.append(effect)
                    verb = "drop" if after is None else "relabel"
                    implementation[d][mode].update({verb: 1, f"{verb}_old_correct": int(effect["old_correct"]),
                                                     f"{verb}_new_correct": int(effect["new_correct"])})
                implementation[d][mode]["changed_cases"] += int(bool(actual))
                recorded["changes"][mode] = actual
            for mode, control in CONTRASTS:
                plus, minus = (set(map(tuple, row["outputs"][s])) for s in (mode, control))
                recorded["contrasts"][f"{mode}_vs_{control}"] = dict(
                    gained_correct=sorted((plus-minus) & gold), lost_correct=sorted((minus-plus) & gold),
                    added_false=sorted((plus-minus) - gold), removed_false=sorted((minus-plus) - gold),
                )
    io.save(dest / "CASE_AUDIT.json", details)
    report = dict(scores=totals, comparisons=comparisons, promoted=promoted, trigger_counts=implementation,
                  per_arm_usage=costs, confirmed_provider_usage=seal["usage"], calls=seal["calls"],
                  seal_sha256=commitment["sha256"], audited_case_scores=2*len(ordered)*len(totals["O"]))
    print("Scored", io.save(dest / "SCORES.json", report), "promote", promoted, flush=True)
    for d, summary in totals.items():
        print(d, {k: (v["joint"], v["precision"], v["fp"]) for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=trial.OUT)
    score(parser.parse_args().dest.resolve())
