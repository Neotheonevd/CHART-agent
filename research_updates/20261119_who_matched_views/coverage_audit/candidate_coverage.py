"""Retrospective coverage of the four frozen, evidence-matched Who&When first choices."""
import argparse
from collections import Counter
from hashlib import sha1
import json
from pathlib import Path


CELLS = ("A_atap", "A_corex", "B_atap", "B_corex")
REVISION = "52282fccaef7a0c32c4680be4813e3f3c96cbbe2"
BLOBS = {"short/CASE_SCORES.json": "f0103457c8a1deff5ec40c6b878adaefd7b0cdd0",
         "short/PREDICTIONS.json": "8d899656388aec51234a46d7e3bc9c9bac7a0889",
         "full/CASE_SCORES.json": "3c50bef85b450a8d3c029671c7f45ee5a5fd143e",
         "full/PREDICTIONS.json": "67a495bfcd0975d73975ad4a58655be27bb22aac"}


def pinned(root, name):
    data = (root / name).read_bytes()
    assert sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == BLOBS[name], name
    return json.loads(data)


def coverage(root, width):
    predictions = pinned(root, width + "/PREDICTIONS.json")
    scores = pinned(root, width + "/CASE_SCORES.json")
    assert set(predictions) == set(scores) == set(CELLS)
    by_cell = {k: {r["case"]: r for r in predictions[k]} for k in CELLS}
    ids = sorted(by_cell[CELLS[0]])
    assert len(ids) == 184 and all(set(by_cell[k]) == set(scores[k]["primary"]) == set(ids) for k in CELLS)
    rows = {"official_text": {}, "structured_exact": {}}
    for case in ids:
        entries = [by_cell[k][case] for k in CELLS]
        group = entries[0]["group"]
        assert all(row["group"] == group for row in entries)
        choices = [(x["agent"].strip().casefold(), x["step"]) for row in entries if (x := row["primary"]) is not None]
        same = len(choices) == 4 and len(set(choices)) == 1
        for parser in rows:
            flags = [scores[k]["primary"][case][parser] for k in CELLS]
            assert all(f["joint"] == (f["agent"] and f["step"]) for f in flags)
            if same:
                assert len({f["joint"] for f in flags}) == 1
            rows[parser][case] = dict(group=group, valid=len(choices), unique_pairs=len(set(choices)), unanimous=same,
                agent=[k for k, f in zip(CELLS, flags) if f["agent"]], step=[k for k, f in zip(CELLS, flags) if f["step"]],
                joint=[k for k, f in zip(CELLS, flags) if f["joint"]])
    return rows


def summarize(rows):
    histogram = Counter(len(r["joint"]) for r in rows)
    return dict(cases=len(rows), individual={k: sum(k in r["joint"] for r in rows) for k in CELLS},
        joint_available=sum(bool(r["joint"]) for r in rows), joint_missing=histogram[0],
        agent_available=sum(bool(r["agent"]) for r in rows), step_available=sum(bool(r["step"]) for r in rows),
        agent_available_step_missing=sum(bool(r["agent"]) and not r["step"] for r in rows),
        separate_correct_parts=sum(bool(r["agent"]) and bool(r["step"]) and not r["joint"] for r in rows),
        unanimous=sum(r["unanimous"] for r in rows), unanimous_wrong=sum(r["unanimous"] and not r["joint"] for r in rows),
        partial_response_sets=sum(r["valid"] < 4 for r in rows), correct_proposal_count={str(i): histogram[i] for i in range(5)})


def run(parent, output, save):
    cases = {width: coverage(parent, width) for width in ("short", "full")}
    tables = {}
    for width, result in cases.items():
        tables[width] = {}
        for parser, records in result.items():
            data = list(records.values())
            cohorts = {g: [r for r in data if r["group"] == g] for g in ("Algorithm-Generated", "Hand-Crafted")}
            assert [len(group) for group in cohorts.values()] == [126, 58]
            tables[width][parser] = {g: summarize(group) for g, group in {"all": data, **cohorts}.items()}
    docs = {"COVERAGE.json": dict(source=REVISION, verified_blobs=BLOBS, cells=CELLS, tables=tables), "PER_CASE.json": cases}
    for name, value in docs.items():
        path = output / name
        raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        if save and not path.exists():
            output.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        assert path.read_bytes() == raw, name
    print(json.dumps(tables["full"]["official_text"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.parent, args.out, args.write)
