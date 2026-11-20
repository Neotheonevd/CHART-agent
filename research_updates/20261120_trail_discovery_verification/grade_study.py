"""Grade sealed predictions using the official TRAIL function and publish compact anonymous coordinates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_study as run
from run_study import io, p
import grade_open as grading
import score_transfer as scoring


def as_set(rows):
    return {tuple(v) for v in rows}


def choices(case, rec, prefix, peer, sauron):
    floor = prefix["default"]
    draft = {f"D{i}": val for i, val in enumerate(floor)}
    raw = rec["verification"]["blind_graph"]
    modes = {name: item["value"] for name, item in rec["verification"].items()}
    for name, flags in (("unbound", dict(binding=False)), ("keep_old", dict(allow_replace=False)),
                        ("two_quotes", dict(second_for_direct=True))):
        modes[name], _ = p.edits(draft, raw["offers"], raw["response"], **flags)
    modes.update(floor=floor, peer=peer, only_discovery=p.unverified(floor, rec["discovery"]["blind"]["response"]),
                 routed=modes[(rec["selected"] or "blind") + "_graph"],
                 sauron_native=sauron[case]["conditions"]["author"]["pairs"],
                 sauron_seven=sauron[case]["conditions"]["within_seven"]["pairs"])
    return modes


def case_activity(rec, prefix, truth):
    floor, fifth = as_set(prefix["default"]), as_set(prefix["expert"])
    result = {}
    for arm, judge in rec["verification"].items():
        reader = "visible" if arm == "visible_graph" else "blind"
        found = as_set(rec["discovery"][reader]["response"])
        unique = found - floor - fifth
        pool = as_set(judge["offers"].values())
        actual = as_set(judge["value"])
        added, removed = actual - floor, floor - actual
        accepted = {v["offer"] for v in judge["accepted"]}
        counts = Counter(traces=1, proposed=len(found), already_in_floor=len(found & floor),
                 genuinely_new=len(unique), genuinely_new_tp=len(unique & truth),
                 new_left_unoffered=len(unique - pool), pool=len(pool), pool_tp=len(pool & truth),
                 decisions=len(judge["response"]), missing_decisions=len(pool)-len(judge["response"]),
                 added_tp=len(added & truth), added_fp=len(added-truth), removed_tp=len(removed & truth),
                 removed_fp=len(removed-truth), accepted_novel_tp=len(added & unique & truth),
                 accepted_novel_fp=len((added & unique)-truth), approved=len(accepted),
                 fifth_only_tp=len((added & fifth)-found & truth),
                 physical_replace=sum(v["removed"] is not None for v in judge["accepted"]))
        for v in judge["response"]:
            pair = tuple(judge["offers"][v["offer"]])
            correct = "true" if pair in truth else "false"
            counts["verdict_" + v["action"] + "_" + correct] += 1
            counts["mode_" + v["kind"] + "_" + correct] += 1
            if v["action"] != "skip":
                counts["positive_source_bound"] += bool(v["at"])
                counts["positive_effect_bound"] += bool(p.distinct(v["at"], v["effect"]))
                if v["offer"] not in accepted:
                    counts["unexecuted_positive_" + correct] += 1
            if v["offer"] in accepted:
                counts["accepted_" + v["kind"] + "_" + correct] += 1
        result[arm] = dict(counts)
    return result


def encode_case(label_blob, phase, modes):
    spans = sorted({loc for draw in modes.values() for pairs in draw.values() for loc,_ in pairs})
    ids = {loc: i for i, loc in enumerate(spans)}
    def encode(pairs):
        return sorted([ids[loc], label] for loc,label in pairs)
    encoded = {}
    for d, predictions in modes.items():
        enc = encoded[d] = {}
        floor = as_set(predictions["floor"])
        enc["floor"] = encode(floor)
        enc["edits"] = {name: [encode(as_set(vals)-floor), encode(floor-as_set(vals))]
                        for name, vals in predictions.items() if name != "floor"}
    return dict(label_blob=label_blob, phase=phase, span_keys=[io.hash_bytes(loc.encode())[:24] for loc in spans],
                draws=encoded)


def independent_sources(rec, trace, rows, case, draw, prefix, labels):
    from open_read import locate
    count = 0
    positions = {e["identifier"]: i for i, e in enumerate(trace.events)}
    drafts = {f"D{i}": pair for i, pair in enumerate(prefix["default"])}
    shown = p.public_pairs(drafts, positions)
    wire_count = 0
    fresh_ids = set()
    for arm, v in {**rec["discovery"], **rec["verification"]}.items():
        if v["meter"]["status"] != "cap":
            box = run.OUT / "wire" / draw / case / arm / "slot_00"
            req = dict(model="deepseek-flash", max_tokens=4096, temperature=0.0, thinking={"type":"disabled"},
                       response_format={"type":"json_object"}, **io.read(box / "REQUEST.json"))
            receipt, = io.read(next(box.glob("attempt_*/api.json")))["receipts"]
            assert io.key(req) == v["meter"]["request"] == io.read(box/"BINDING.json")["key"] == receipt["request_hash"]
            assert not receipt["dry_run"] and receipt["requested_model"] == "deepseek-flash"
            payload = json.loads(req["messages"][1]["content"])
            assert io.key(payload) == v["payload"] and payload["sources"] == rows
            assert list(payload["categories"]) == list(labels)
            assert set(payload) == ({"sources","categories","definitions"} |
                ({"draft"} if arm != "blind" else set()) |
                ({"offers"} if arm in rec["verification"] else set()))
            if "draft" in payload:
                assert payload["draft"] == shown
            if arm in rec["verification"]:
                assert payload["offers"] == p.public_pairs(v["offers"], positions)
                assert req["messages"][0]["content"] == p.REVIEW + (p.INDEPENDENT if arm=="blind_direct" else p.CONTEST)
            else:
                assert req["messages"][0]["content"] == p.DISCOVERY + (p.DRAFT_VISIBLE if arm == "visible" else "")
            wire_count += 1
        if v["meter"].get("id_hash"):
            fresh_ids.add(v["meter"]["id_hash"])
    for v in rec["verification"].values():
        for item in v["response"]:
            for key in ("at", "effect", "before"):
                ref = item[key]
                if ref:
                    e, start, length, digest = ref
                    quote = trace.events[e]["text"][start:start+length]
                    assert io.hash_bytes(quote.encode()) == digest
                    assert locate(dict(event=e, quote=quote), trace, rows) == ref
                    count += 1
    return count, wire_count, fresh_ids


def grade(dest):
    spec = run.registered()
    seal = io.read(run.OUT / "SEALED.json")
    assert seal["routes"] == io.sha(run.OUT / "ROUTES.json")
    assert seal["registration"] == io.sha(run.OUT / "REGISTRATION.json")
    prefixes = io.read(run.TRANSFER / "TARGET_PREFIXES.json")["trail"]
    peer = io.read(io.VALUES / "PREDICTIONS.json")
    bench = run.ROOT / "runs/trail_sauron_full117_20261120_01"
    assert io.sha(bench / "PREDICTIONS.json") == io.read(bench / "FROZEN.json")["PREDICTIONS.json"]
    sauron = io.read(bench / "PREDICTIONS.json")
    config = io.read(io.TRAIL / "SCORING_INPUTS.json")
    front, traces, tax = run.target_inputs.trail_context()
    cats = config["categories"]
    assert set(cats) == set(tax["categories"])
    sys.path.insert(0, str(io.TRAIL / "scripts"))
    from evaluate import label_at
    from location_protocol import mapped_pairs
    # Use the geometry constructor shared with the actual same-model Sauron evaluation.
    sys.path.insert(0, str(run.ROOT / "scripts/trail_sauron_full_20261120"))
    from score_full import geometry

    values = {"M": {}, "N": {}}
    mapped = {"M": {}, "N": {}}
    activity, detail, coords, all_ids = {}, {}, [], set()
    fees = {d: {arm: Counter() for arm in (*run.ARMS, "routed", "peer")} for d in values}
    samples = spec["sample"]
    for d in values:
        assert seal["cases"][d] == io.key([io.sha(run.OUT / "live" / d / (c + ".json")) for c in samples])
    raw_receipts = run.ROOT / "runs/trail_value_use117_20261119_01/generation/live"
    for c, entry in samples.items():
        doc, truth = label_at(scoring.TRUTH, c, config)
        events = front.events_for(io.RAW_TRAIL, traces[c])
        geom = geometry(events)
        trace = run.target_inputs.trace_for("trail", c)
        exposure = run.source.exposure(trace)
        assert io.key(exposure) == entry["sources"]
        case = detail[c] = {}
        view = {}
        for d in values:
            previous = prefixes[d][c]
            rec = io.read(run.OUT / "live" / d / (c + ".json"))
            coordinates = choices(c, rec, previous, peer[d][c]["peer"], sauron)
            values[d][c] = coordinates
            mapped[d][c] = {arm: mapped_pairs(v, geom, events)[0] for arm, v in coordinates.items()}
            activity[d, c] = case_activity(rec, previous, truth)
            nproof, wires, ids = independent_sources(rec, trace, exposure, c, d, previous, tax["categories"])
            assert all_ids.isdisjoint(ids)
            all_ids.update(ids)
            view[d] = {arm: [[loc, cats.index(label)] for loc,label in pairs] for arm,pairs in coordinates.items()}
            debit = sum(x["debit"] for x in previous["meters"])
            selected = (rec["selected"] or "blind") + "_graph"
            path_cost = {}
            for method in run.ARMS:
                reader = "visible" if method == "visible_graph" else "blind"
                spent = debit + rec["discovery"][reader]["meter"]["debit"] + rec["verification"][method]["meter"]["debit"]
                assert spent <= run.old.CAP
                path_cost[method] = spent
            path_cost["routed"] = path_cost[selected]
            old = raw_receipts / d / "native/cases" / c / "full"
            last = [io.read(old / ("call_%02d" % i) / "CACHE.json") for i in (1, 2)]
            path_cost["peer"] = debit + sum(m["tokens"] + m["liability"] for m in last)
            assert path_cost["peer"] <= run.old.CAP
            for arm, amount in path_cost.items():
                fees[d][arm].update(cases=1, logical_slots=7, path_debit=amount)
            case[d] = dict(selected=rec["selected"], stratum=entry["stratum"], activity=activity[d,c],
                           source_coordinates=nproof, wire_requests=wires, cost=path_cost, outputs=coordinates)
        coords.append(encode_case(config["labels"][c]["blob"], entry["phase"], view))

    grades, groups, families = grading.trail_grades(values)
    mgrades, mgroups, _ = grading.trail_grades(mapped)
    assert groups == mgroups
    groups["development"] = [c for c in samples if samples[c]["phase"] == "development"]
    assert set(groups["confirm"]) == {c for c,r in samples.items() if r["phase"] == "evaluation"}
    scores = grading.counts("trail", grades, groups)
    mapped_scores = grading.counts("trail", mgrades, groups)
    by_group = {}
    for d in values:
        by_group[d] = {}
        for group, ids in groups.items():
            methods = {}
            for arm in run.ARMS:
                ctr = Counter()
                for c in ids:
                    ctr.update(activity[d,c][arm])
                methods[arm] = dict(ctr)
            by_group[d][group] = methods
        for c in samples:
            detail[c][d]["official"] = grades[d][c]
    comparisons = scoring.contrasts(grades, groups, families,
        ("peer","visible_graph","blind_direct","expert_graph","unbound","two_quotes","keep_old","only_discovery","floor",
         "sauron_native"), ("joint","precision"), candidate="blind_graph")
    routed = scoring.contrasts(grades, {"confirm":groups["confirm"]}, families, ("blind_graph","visible_graph","peer"),
                               ("joint","precision"), candidate="routed")
    promoted = (comparisons["all"]["peer"]["joint"]["ci95_pp"][0] > 0 and all(
                x["delta_pp"] > 0 if metric == "joint" else x["delta_pp"] >= 0
                for g in ("all","confirm") for metric in ("joint","precision")
                for x in comparisons[g]["peer"][metric]["draws"].values()))
    previous_ids = {m["id_hash"] for bench_rows in io.read(run.PREVIOUS/"LEDGERS.json").values()
                    for group in bench_rows.values() for row in group.values() for m in row.values() if m.get("id_hash")}
    previous_ids.update(m["id_hash"] for group in io.read(run.PREVIOUS/"FOLLOW_LEDGERS.json").values()
                        for row in group.values() for m in row.values() if m.get("id_hash"))
    assert len(all_ids) == seal["counts"].get("complete",0) and all_ids.isdisjoint(previous_ids)
    stats = dict(scores=scores, mapped_scores=mapped_scores, comparisons=comparisons, route_comparisons=routed,
                 mechanism=by_group, fees=fees, receipts=seal, routes=io.read(run.OUT / "ROUTES.json")["routes"],
                 source_coordinates=sum(detail[c][d]["source_coordinates"] for c in samples for d in values),
                 wire_requests=sum(detail[c][d]["wire_requests"] for c in samples for d in values),
                 preceding_experiment_ids_checked=len(previous_ids),
                 promotion=promoted)
    patch = {k: config["syntax_repair"][k] for k in ("original_sha256","deleted_byte_index","effective_sha256")}
    package = dict(categories=cats, syntax_repair=patch, cases=coords)
    io.save(dest / "NUMERIC.json", stats)
    io.save(dest / "PREDICTION_COORDS.json", package)
    io.save(dest / "LOCAL_CASES.json", detail)
    for d in values:
        print(d, {m:(scores[d]["all"][m]["joint"], scores[d]["all"][m]["precision"])
                  for m in ("floor","peer","blind_graph","visible_graph","blind_direct","expert_graph","routed")}, flush=True)
    print("Promote", promoted, "source coordinates", stats["source_coordinates"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=run.OUT)
    grade(cli.parse_args().dest)
