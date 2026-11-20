"""Pair fully observed arms and verify the concrete local edits against published source coordinates."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trial
from trial import read, save


def run(kit, parent, reader, traces, write):
    p, base, tax, _ = trial.setup(kit, parent, reader)
    evidence = trial.previous.previous.decode(read(kit / "EVIDENCE.json"))
    meters, cases, edits = (read(kit / n) for n in ("RECEIPTS.json", "CASES.json", "EDITS.json"))
    result = {}
    for d in p["draws"]:
        full = {}
        for other in ("peer", "learned_legacy"):
            ids = []
            for c in p["cases"]:
                paths = [evidence[d][c]["details"][a]["calls"] for a in ("bound", other)]
                if all(len(path) == 7 and all(meters[d][c][h]["status"] == "COMPLETE" and meters[d][c][h]["valid"] for h in path) for path in paths):
                    ids.append(c)
            summary = {a: {metric: sum(cases[c]["views"]["native"][d][a][metric] for c in ids) / len(ids)
                           for metric in ("joint", "precision")} for a in ("bound", other)}
            full[other] = dict(n=len(ids), excluded=sorted(set(p["cases"]) - set(ids)), means=summary)
        examples = []
        for row in base["cases"]:
            c = row["case"]
            actions = edits[d].get(c, {}).get("bound", [])
            if not actions:
                continue
            entry = evidence[d][c]
            events = trial.front.events_for(traces, row)
            raw = read(traces / (c + ".json"))
            shared, details = entry["shared"], entry["details"]["bound"]
            desc, tests, ends, _ = trial.context(shared, details["selected"], events)
            regions = trial.binding.field_regions(events, raw)
            _, atoms, fields = trial.binding.prepare(desc, shared["intervals"], events, tax, tests, ends, regions, "bound")
            for action in actions:
                example = dict(case=c, operation=action)
                if action["verdict"] in ("history_echo", "wrapper_echo"):
                    matches = []
                    for r in details["answer"]["draft_reviews"]:
                        if r["draft_id"] != action["draft_id"] or r["kind"] != action["verdict"]:
                            continue
                        record = {}
                        for n, side in (("at", "left"), ("witness", "right")):
                            i = r[n]
                            if i not in atoms or not r[side].get("quote"):
                                break
                            atom = atoms[i]
                            start, stop = r[side]["quote"]
                            record[side] = dict(span=atom["span"], start=atom["start"]+start, stop=atom["start"]+stop,
                                                roles=sorted(trial.binding.roles(fields[i], r[side], "quote")))
                        if len(record) == 2:
                            matches.append(record)
                    example["recorded_witnesses"] = matches
                examples.append(example)
        result[d] = dict(complete_pairs=full, local_edits=examples)
    if write:
        save(kit / "SENSITIVITY.json", result)
    assert read(kit / "SENSITIVITY.json") == result
    print("verified complete-response comparisons and", sum(len(v["local_edits"]) for v in result.values()), "local edits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit", type=Path, default=HERE.parent)
    for name in ("parent", "reader", "traces"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
