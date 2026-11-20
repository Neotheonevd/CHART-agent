"""Seal, audit and score all Sauron and frozen CERI predictions using the same GAIA labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from one import OUT, PARENT, PILOT, PILOT_SCRIPTS, READER, ROOT, TRACES, digest, read, sha, write
sys.path.insert(0, str(PILOT_SCRIPTS))
from grade_pilot import geometry, validate_public


def audit_raw(case, doc, pool, historic):
    assert len(doc["receipts"]) == len(list(pool.glob("*/STATUS.json")))
    for r in doc["receipts"]:
        directory = pool / ("%04d" % r["call"])
        assert sha(directory / "request.json") == r["request_sha256"] and read(directory / "STATUS.json") == r
        if r["status"] != "COMPLETE":
            continue
        raw = read(directory / "response.json")
        assert sha(directory / "response.json") == r["response_sha256"] and digest(raw["id"]) == r["id_hash"]
        assert raw["model"] == "deepseek-flash" and raw["usage"]["total_tokens"] == r["tokens"]
        assert r["id_hash"] not in historic


def seal(offline):
    p = read(OUT / "PROTOCOL.json")
    pilot = read(PILOT / "PREDICTIONS.json")
    assert set(pilot) == set(p["pilot_hashes"])
    rows = {r["case"]: r for r in read(PARENT / "PROTOCOL.json")["cases"]}
    sys.path.insert(0, str(PARENT / "scripts"))
    import front
    cats = read(PARENT / "TAXONOMY.json")["categories"]
    historic = set(read(READER / "PAST_REPLY_HASHES.json"))
    historic.update(r["id_hash"] for group in read(READER / "RECEIPTS.json").values() for case in group.values()
                    for r in case.values() if r["status"] == "COMPLETE")
    union = set()
    docs, counts = {}, Counter()
    for c in p["cases"]:
        doc = read(OUT / "records" / ("offline" if offline else "live") / (c + ".json"))
        pool = PILOT / "native_fork/physical" / c if c in pilot else OUT / "physical" / c
        audit_raw(c, doc, pool, historic)
        events = front.events_for(TRACES, rows[c])
        ids, total = validate_public(c, doc, cats, {e["span_id"] for e in events})
        assert not ids & union
        union.update(ids)
        if c in pilot:
            assert digest(doc) == digest(pilot[c]) == p["pilot_hashes"][c]
        for name, value in total.items():
            counts[("inherited_" if c in pilot else "new_") + name] += value
        counts["pilot_receipts" if c in pilot else "new_receipts"] += len(ids)
        counts["unsettled"] += sum(r["status"] != "COMPLETE" for r in doc["receipts"])
        if offline:
            assert digest(doc) == digest(read(OUT / "records/live" / (c + ".json")))
        docs[c] = doc
    write(OUT / "PREDICTIONS.json", docs)
    write(OUT / "FROZEN.json", {n: sha(OUT / n) for n in ("PREDICTIONS.json", "PREFLIGHT.json", "PROTOCOL.json")})
    if offline:
        write(OUT / "REPLAYED.json", dict(traces=len(docs), counts=counts, predictions=sha(OUT / "PREDICTIONS.json")))
    print("all source receipts verified", len(docs), dict(counts), flush=True)


def predictions(doc, c, ceri):
    result = {"sauron_seven": doc["conditions"]["within_seven"]["pairs"], "sauron_native": doc["conditions"]["author"]["pairs"]}
    for d in ("I", "J"):
        for arm in ("peer", "fitted_graph", "manual_graph", "anchor"):
            result[arm + "_" + d] = ceri[d][c][arm]
    return result


def analyze(kit, parent, reader, traces, labels, scorer=None, write_results=False):
    sys.path.insert(0, str(parent / "scripts"))
    import front
    from evaluate import interval, label_at
    from indexed_portable import averages, measurement
    from location_protocol import mapped_pairs
    p = read(kit / "PROTOCOL.json")
    assert all(sha(kit / n) == h for n, h in read(kit / "FROZEN.json").items())
    assert sha(reader / "PREDICTIONS.json") == p["pinned_reader_predictions"] and sha(reader / "FROZEN.json") == p["pinned_reader"]
    assert sha(parent / "PROTOCOL.json") == p["parent_protocol"]
    spec = read(parent / "SCORING_INPUTS.json")
    rows = {r["case"]: r for r in read(parent / "PROTOCOL.json")["cases"]}
    docs, ceri = read(kit / "PREDICTIONS.json"), read(reader / "PREDICTIONS.json")
    cats = spec["categories"]
    groups = {k: p["cohorts"][k] for k in ("all", "confirm", "design")}
    groups["outside_pilot_115"] = [c for c in groups["all"] if c not in p["pilot_hashes"]]
    groups["unpatched_116"] = [c for c, row in rows.items() if row["reference_case"] != spec["syntax_repair"]["case"]]
    per_case, matrix, independent = {}, {}, {}
    if scorer:
        from official_pilot import scoring_function
        from sklearn.metrics import f1_score
        official = scoring_function(scorer)
    for c in p["cases"]:
        doc = docs[c]
        entries = predictions(doc, c, ceri)
        ev = front.events_for(traces, rows[c])
        spans = {r["span_id"] for r in ev}
        validate_public(c, doc, cats, spans)
        geom = geometry(ev)
        data, gold = label_at(labels, c, spec)
        limited = [r for r in doc["receipts"] if r["within_seven"]]
        assert len(limited) <= 7 and sum(r.get("tokens", 0) + (r["reserve"] if r["status"] != "COMPLETE" else 0) for r in limited) <= 360000
        case = per_case[c] = dict(author_status=doc["status"], pilot=c in p["pilot_hashes"], calls=doc["calls"], tokens=doc["tokens"],
                                  seven_calls=len(limited), seven_tokens=sum(r.get("tokens", 0) for r in limited),
                                  infrastructure=dict(Counter(r["status"] for r in doc["receipts"])),
                                  decisions={k: v["decided_records"] for k, v in doc["conditions"].items()}, measures={})
        for view in ("native", "mapped"):
            dest = case["measures"][view] = {}
            for arm, coord in entries.items():
                pairs = set(map(tuple, coord if view == "native" else mapped_pairs(coord, geom, ev)[0]))
                m = matrix[c, view, arm] = measurement(gold, pairs)
                dest[arm] = dict(joint=m[0], precision=m[1], location=m[2], tp=len(pairs & gold), fp=len(pairs - gold), fn=len(gold - pairs))
                if scorer:
                    y = independent[c, view, arm] = official(data, {"errors": [dict(location=x, category=k) for x, k in pairs]}, cats)
                    assert math.isclose(y["joint_accuracy"], m[0], abs_tol=1e-12) and math.isclose(y["location_accuracy"], m[2], abs_tol=1e-12)
    result, paired, coverage = {}, {}, {}
    verified_aggregates = 0
    for cohort, ids in groups.items():
        coverage[cohort] = dict(cases=len(ids), native_finished=sum(docs[c]["status"] == "complete" for c in ids),
                                all_criteria_native=sum(per_case[c]["decisions"]["author"] == 21 for c in ids),
                                seven_decided=sum(per_case[c]["decisions"]["within_seven"] for c in ids),
                                author_decided=sum(per_case[c]["decisions"]["author"] for c in ids),
                                native_calls=sum(docs[c]["calls"] for c in ids), reported_tokens=sum(docs[c]["tokens"] for c in ids),
                                seven_calls=sum(per_case[c]["seven_calls"] for c in ids), seven_tokens=sum(per_case[c]["seven_tokens"] for c in ids))
        for view in ("native", "mapped"):
            tab = result.setdefault(view, {})[cohort] = {}
            for arm in per_case[ids[0]]["measures"][view]:
                metrics = averages([matrix[c, view, arm] for c in ids], cats)
                tab[arm] = {**metrics, **{k: sum(per_case[c]["measures"][view][arm][k] for c in ids) for k in ("tp", "fp", "fn")}}
                if scorer:
                    vals = [independent[c, view, arm] for c in ids]
                    for local, off in (("location_category_joint", "joint_accuracy"), ("location_accuracy", "location_accuracy")):
                        assert math.isclose(metrics[local], sum(v[off] for v in vals)/len(vals), abs_tol=1e-12)
                    f1 = f1_score([y["y_true"] for y in vals], [y["y_pred"] for y in vals], average="weighted", zero_division=0)
                    assert math.isclose(metrics["weighted_category_f1"], f1, abs_tol=1e-12)
                    verified_aggregates += 1
            if cohort not in ("all", "confirm"):
                continue
            comparisons = paired.setdefault(view, {})[cohort] = {}
            for ceri_arm in ("fitted_graph", "manual_graph", "peer"):
                for baseline in ("sauron_native", "sauron_seven"):
                    ds = [tuple(sum(matrix[c, view, ceri_arm + "_" + d][k] for d in ("I", "J"))/2 - matrix[c, view, baseline][k]
                                for k in (0, 1)) for c in ids]
                    comparisons[ceri_arm + "_vs_" + baseline] = dict(joint=sum(j for j, _ in ds)/len(ds),
                                                                    precision=sum(v for _, v in ds)/len(ds), interval95=interval(ds))
    data = dict(tables=result, contrasts=paired, coverage=coverage, frozen=sha(kit / "FROZEN.json"), actual_cny=None)
    for n, value in (("PER_CASE.json", per_case), ("SCORES.json", data)):
        if write_results:
            write(kit / n, value)
        assert digest(value) == digest(read(kit / n))
    if scorer:
        rec = dict(official_blob=spec["official_scorer_blob"], pair_records=len(independent), aggregate_records=verified_aggregates,
                   scores=sha(kit / "SCORES.json"))
        if write_results:
            write(kit / "OFFICIAL_CHECK.json", rec)
        assert rec == read(kit / "OFFICIAL_CHECK.json")
    print("full GAIA verified", coverage["all"], "official groups", verified_aggregates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("sealed", "offline", "scores"))
    cli.add_argument("--kit", type=Path, default=OUT)
    cli.add_argument("--parent", type=Path, default=PARENT)
    cli.add_argument("--reader", type=Path, default=READER)
    cli.add_argument("--traces", type=Path, default=TRACES)
    cli.add_argument("--labels", type=Path)
    cli.add_argument("--scorer", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.stage == "scores":
        if not args.labels:
            cli.error("Provide the official scoring labels.")
        analyze(args.kit, args.parent, args.reader, args.traces, args.labels, args.scorer, args.write)
    else:
        seal(args.stage == "offline")
