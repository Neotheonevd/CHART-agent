"""Recompute O/P wrong-category additions from portable predictions and raw official labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from verify_public import category, read, reference_files


def diagnose(coordinates, labels):
    packet = read(coordinates)
    cases, names = packet["cases"], packet["categories"]
    assert len(cases) == 117 and len(names) == 21
    references = reference_files(labels, {case["label_blob"] for case in cases})
    repair = packet["syntax_repair"]
    totals = {draw: {group: Counter() for group in ("all", "confirm", "development")} for draw in ("O", "P")}
    for case in cases:
        raw = references[case["label_blob"]]
        if hashlib.sha256(raw).hexdigest() == repair["original_sha256"]:
            offset = repair["deleted_byte_index"]
            assert raw[offset:offset+1] == b","
            raw = raw[:offset] + raw[offset+1:]
            assert hashlib.sha256(raw).hexdigest() == repair["effective_sha256"]
        truth = {(hashlib.sha256(record["location"].encode()).hexdigest()[:24], category(record["category"], names))
                 for record in json.loads(raw)["errors"]}
        locations = {location for location, _ in truth}
        positions = case["span_keys"]

        def pairs(coords):
            assert all(type(i) is int and 0 <= i < len(positions) and type(k) is int and 0 <= k < len(names)
                       for i, k in coords)
            result = {(positions[i], k) for i, k in coords}
            assert len(result) == len(coords)
            return result

        assert set(case["draws"]) == set(totals)
        for draw, values in case["draws"].items():
            floor = pairs(values["floor"])
            extra = {}
            for mode in ("blind3", "challenge"):
                added, removed = map(pairs, values["edits"][mode])
                assert not added & floor and removed <= floor
                extra[mode] = added
            wrong_categories = {}
            row = Counter(traces=1)
            for mode, added in extra.items():
                false = added - truth
                wrong = {(loc, cat) for loc, cat in false if loc in locations}
                wrong_categories[mode] = wrong
                row.update({f"{mode}_new_true": len(added & truth), f"{mode}_new_false": len(false),
                            f"{mode}_wrong_category_at_annotated_span": len(wrong),
                            f"{mode}_other_span": len(false - wrong),
                            f"{mode}_traces_with_wrong_category_at_annotated_span": int(bool(wrong))})
            row["wrong_category_retained_at_exact_span"] = len(wrong_categories["blind3"] & wrong_categories["challenge"])
            row["wrong_category_removed_at_exact_span"] = len(wrong_categories["blind3"] - wrong_categories["challenge"])
            row["wrong_category_added_at_exact_span"] = len(wrong_categories["challenge"] - wrong_categories["blind3"])
            totals[draw]["all"].update(row)
            totals[draw]["confirm" if case["phase"] == "evaluation" else "development"].update(row)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.coordinates, args.labels)
    encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.dest.exists():
        assert args.dest.read_bytes() == encoded.encode("utf8")
    else:
        with args.dest.open("xb") as stream:
            stream.write(encoded.encode("utf8"))
    print(json.dumps({draw: groups["all"] for draw, groups in result.items()}, sort_keys=True))
