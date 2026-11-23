"""Compare same-span TRAIL category substitution using six archived calls per path."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from verify_public import category, read, reference_files


TRAIN = ("M", "N")
TEST = ("O", "P")
MODES = ("blind", "always_fifth", "learned_fifth")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, document):
    data = (json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, path
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return sha256(data).hexdigest()


def pairs(items):
    result = set(map(tuple, items))
    assert len(items) == len(result)
    return result


def restore(doc, sample, mode):
    positions = sample["span_keys"]
    floor = {(positions[i], c) for i, c in doc["floor"]}
    add, remove = doc["edits"][mode]
    assert not remove
    return floor, {(positions[i], c) for i, c in add}


def prepare(out):
    # These imports are needed only on the original experiment machine.
    import run_study as study
    from recover_fresh import DEFAULT as op

    front, traces, taxonomy = study.target_inputs.trail_context()
    previous = study.OUT
    cohorts = read(previous / "INPUTS.json")["sample"]
    annotation_index = read(study.io.TRAIL / "SCORING_INPUTS.json")
    files = {"mn_paths": previous / "PUBLIC_PATHS.json", "op_paths": op / "FRESH_PATHS.json",
             "mn_coords": previous / "PREDICTION_COORDS.json", "op_coords": op / "FRESH_COORDS.json"}
    originals = {k: read(v) for k, v in files.items()}
    op_check = read(op / "INDEPENDENT_SCORE_CHECK.json")
    assert digest(files["op_coords"]) == op_check["outputs"]["FRESH_COORDS.json"]
    docs = (originals["mn_coords"], originals["op_coords"])
    categories = annotation_index["categories"]
    assert categories == docs[0]["categories"] == docs[1]["categories"] == taxonomy["categories"]
    coord = [{c["label_blob"]: c for c in doc["cases"]} for doc in docs]
    cases = {}
    for case_id, sample in cohorts.items():
        # Only public trace content and annotation blob IDs enter prepare.
        trace = traces[case_id]
        assert trace["raw_blob"] == sample["raw_blob"]
        events = front.events_for(study.io.RAW_TRAIL, trace)
        spans = [sha256(r["span_id"].encode()).hexdigest()[:24] for r in events]
        assert len(spans) == len(set(spans))
        annotation = annotation_index["labels"][case_id]["blob"]
        assert annotation not in cases
        lineage = {}
        for index, family in enumerate(("mn", "op")):
            scope = coord[index][annotation]
            assert scope["phase"] == sample["phase"]
            raw = originals[f"{family}_paths"][sample["raw_blob"]]
            assert raw["source_hash"] == sample["sources"]
            for draw, data in raw["draws"].items():
                assert draw in (TRAIN if index == 0 else TEST)
                def encode(items):
                    assert all(type(i) is int and 0 <= i < len(spans) and type(k) is int and 0 <= k < len(categories)
                               for i, k in items)
                    return [(spans[i], k) for i, k in items]

                floor = set(encode(data["floor"]))
                proposed = encode(data["discoveries"]["blind"] if index == 0 else data["found"])
                blind = [p for p in proposed if p not in floor][:3]
                observed_floor, observed_blind = restore(scope["draws"][draw], scope,
                                                        "only_discovery" if index == 0 else "blind3")
                assert (floor, set(blind)) == (observed_floor, observed_blind)
                row = dict(floor=sorted(floor), blind=blind, fifth=encode(data["extra"]), sixth=proposed,
                           discovery_request=data["request_hashes"]["blind"] if index == 0 else
                           data["requests"].get("discover"))
                if index == 1:
                    _, row["challenge"] = restore(scope["draws"][draw], scope, "challenge")
                    row["challenge"] = sorted(row["challenge"])
                    row["eligible"] = data["eligible"]
                lineage[draw] = row
        assert set(lineage) == set(TRAIN + TEST)
        cases[annotation] = dict(phase=sample["phase"], draws=lineage)
    assert Counter(c["phase"] for c in cases.values()) == {"development": 40, "evaluation": 77}
    result = dict(categories=categories, syntax_repair=docs[1]["syntax_repair"], cases=cases,
                  sources={k: digest(v) for k, v in files.items()})
    print("Sealed category transfer inputs", save(out / "INPUTS.json", result))


def gold(packet, labels, requested):
    repair = packet["syntax_repair"]
    for key, raw in reference_files(labels, requested).items():
        if sha256(raw).hexdigest() == repair["original_sha256"]:
            i = repair["deleted_byte_index"]
            assert raw[i:i+1] == b","
            raw = raw[:i] + raw[i+1:]
            assert sha256(raw).hexdigest() == repair["effective_sha256"]
        labels_at = {(sha256(e["location"].encode()).hexdigest()[:24], category(e["category"], packet["categories"]))
                     for e in json.loads(raw)["errors"]}
        yield key, labels_at


def conflicts(row):
    selected = pairs(row["blind"])
    unseen = pairs(row["fifth"]) - selected - pairs(row["floor"])
    by_span = defaultdict(set)
    for span, proposed in unseen:
        by_span[span].add(proposed)
    count = Counter(span for span, _ in selected)
    for span, current in sorted(selected):
        # One proposal per event and one new category in the fifth-step responses.
        if count[span] == 1 and len(by_span[span]) == 1:
            alternate, = by_span[span]
            yield (span, current), (span, alternate)


def fit(packet, labels):
    development = {key for key, case in packet["cases"].items() if case["phase"] == "development"}
    archive = dict(gold(packet, labels, development))
    observations = defaultdict(lambda: defaultdict(list))
    for key in sorted(development):
        for draw in TRAIN:
            for original, alternative in conflicts(packet["cases"][key]["draws"][draw]):
                direction = original[1], alternative[1]
                observations[direction][key].append(int(alternative in archive[key]) - int(original in archive[key]))
    model = []
    for (original, alternative), traces in sorted(observations.items()):
        signs = Counter(tuple(sorted(set(values))) for values in traces.values())
        positive = sum(count for v, count in signs.items() if 1 in v and -1 not in v)
        negative = sum(count for v, count in signs.items() if -1 in v)
        model.append(dict(original=original, alternative=alternative, examples=len(traces), positive=positive,
                          negative=negative, trigger=positive >= 2 and negative == 0))
    return model


def infer(out, labels):
    inputs = out / "INPUTS.json"
    packet = read(inputs)
    rules = fit(packet, labels)
    active = {(r["original"], r["alternative"]) for r in rules if r["trigger"]}
    predictions = {}
    for key, case in packet["cases"].items():
        if case["phase"] != "evaluation":
            continue
        row = predictions[key] = {}
        for d in TEST:
            source = case["draws"][d]
            selected = pairs(source["blind"])
            possible = list(conflicts(source))
            chosen = [(old, new) for old, new in possible if (old[1], new[1]) in active]
            values = {}
            for name, changes in zip(MODES, ([], possible, chosen), strict=True):
                improved = (selected - {old for old, _ in changes}) | {new for _, new in changes}
                assert len(improved) == len(selected) and {s for s, _ in improved} == {s for s, _ in selected}
                values[name] = dict(added=sorted(improved), applied=changes)
            row[d] = values
    assert len(predictions) == 77
    pid = save(out / "PREDICTIONS.json",
               dict(input_sha256=digest(inputs), code_sha256=digest(Path(__file__)), rules=rules, predictions=predictions))
    print("Sealed 77 O/P category predictions", pid, "active rules", len(active))


def measure(predicted, truth):
    tp = len(predicted & truth)
    return dict(tp=tp, fp=len(predicted)-tp, fn=len(truth)-tp, n=1,
                joint=tp/len(truth) if truth else 0, precision=tp/len(predicted) if predicted else 0)


def coverage(row, truth, selected):
    """Best-case number of corrections at occupied spans, preserving all true predictions."""
    reported = pairs(row["floor"]) | selected
    missed_by_span, wrong_by_span = defaultdict(set), Counter()
    at_gold = {span for span, _ in truth}
    for span, label in truth - reported:
        missed_by_span[span].add(label)
    for span, _ in selected - truth:
        if span in at_gold:
            wrong_by_span[span] += 1
    result = Counter(wrong_at_annotated_span=sum(wrong_by_span.values()))
    for span, count in wrong_by_span.items():
        missing = missed_by_span[span]
        if not missing:
            result["wrong_where_all_gold_already_reported"] += count
        result["oracle_any_category"] += min(count, len(missing))
        for name, pool in (("fifth_only", pairs(row["fifth"])),
                           ("five_plus_six", pairs(row["fifth"]) | pairs(row["sixth"]))):
            result[f"oracle_{name}"] += min(count, sum((span, x) in pool for x in missing))
    return result


def score(out, labels):
    inputs, prediction = out / "INPUTS.json", out / "PREDICTIONS.json"
    packet, frozen = read(inputs), read(prediction)
    assert frozen["input_sha256"] == digest(inputs) and frozen["code_sha256"] == digest(Path(__file__))
    outputs = frozen["predictions"]
    assert set(outputs) == {k for k, c in packet["cases"].items() if c["phase"] == "evaluation"}
    all_labels = dict(gold(packet, labels, set(packet["cases"])))
    summary = {d: {name: Counter() for name in MODES} for d in TEST}
    headroom = defaultdict(Counter)
    details = {}
    for key, truth in all_labels.items():
        case = packet["cases"][key]
        for d in TRAIN + TEST:
            row = case["draws"][d]
            for mode in ("blind", "challenge") if d in TEST else ("blind",):
                cap = coverage(row, truth, pairs(row[mode]))
                headroom[(d, "all", mode)].update(cap)
                headroom[(d, case["phase"], mode)].update(cap)
        if key not in outputs:
            continue
        trace = details[key] = {}
        for d in TEST:
            source = case["draws"][d]
            draft = pairs(source["floor"])
            baseline = pairs(source["blind"]) | draft
            trace[d] = dict(request=source.get("discovery_request"), conditions={})
            base_hits = len(truth & baseline)
            for name, choice in outputs[key][d].items():
                variant = pairs(choice["added"]) | draft
                hits_delta = len(truth & variant) - base_hits
                win = "win" if hits_delta > 0 else "loss" if hits_delta < 0 else "tie"
                trace[d]["conditions"][name] = dict(applied=choice["applied"], paired=win,
                                                    gained=sorted((variant - baseline) & truth),
                                                    lost=sorted((baseline - variant) & truth))
                assert len(variant) == len(baseline)
                summary[d][name].update(measure(variant, truth))
                summary[d][name].update({win: 1, "changes": len(choice["applied"]),
                                         "changed_traces": int(bool(choice["applied"]))})
    for table in summary.values():
        for v in table.values():
            assert v["n"] == 77 and v["win"] + v["loss"] + v["tie"] == 77
            for k in ("joint", "precision"):
                v[k] = round(100*v[k]/v["n"], 5)
    metrics = {d: {g: {m: headroom[d, g, m] for m in ("blind", "challenge") if (d, g, m) in headroom}
                   for g in ("all", "development", "evaluation")} for d in TRAIN + TEST}
    save(out / "CASE_AUDIT.json", details)
    print("Category transfer results",
          save(out / "RESULTS.json", dict(predictions_sha256=digest(prediction), scores=summary, headroom=metrics)))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "score"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out)
    elif args.labels is None:
        parser.error("--labels is required for infer and score")
    elif args.stage == "infer":
        infer(args.out, args.labels)
    else:
        score(args.out, args.labels)
