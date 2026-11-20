"""Rescore every released original-span prediction from official GAIA reference JSON; no API needed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def category(raw, names):
    if not raw:
        return ""
    raw = raw.lower().strip()
    joined = raw.replace(" ", "")
    for i, name in enumerate(names):
        if joined == name.lower().replace(" ", ""):
            return i
    for i, name in enumerate(names):
        if joined in name.lower().replace(" ", ""):
            return i
    return raw


def reference_files(root, requested):
    found = {}
    for f in root.rglob("*.json"):
        raw = f.read_bytes()
        for content in (raw, raw.replace(b"\r\n", b"\n")):
            key = blob(content)
            if key in requested:
                found[key] = content
                break
        if found.keys() == requested:
            break
    if found.keys() != requested:
        raise ValueError(f"Matched {len(found)} of {len(requested)} distinct official reference blobs")
    return found


def check(folder, labels):
    packet = read(folder / "PREDICTION_COORDS.json")
    result = read(folder / "NUMERIC.json")
    samples, names, patch = packet["cases"], packet["categories"], packet["syntax_repair"]
    assert len(samples) == 117 and len(names) == len(set(names)) == 21
    refs = reference_files(labels, {r["label_blob"] for r in samples})
    totals = {}
    for case in samples:
        raw = refs[case["label_blob"]]
        if hashlib.sha256(raw).hexdigest() == patch["original_sha256"]:
            i = patch["deleted_byte_index"]
            assert raw[i:i+1] == b","
            raw = raw[:i] + raw[i+1:]
            assert hashlib.sha256(raw).hexdigest() == patch["effective_sha256"]
        errors = json.loads(raw)["errors"]
        truth = {(hashlib.sha256(e["location"].encode()).hexdigest()[:24], category(e["category"], names))
                 for e in errors}
        true_spans = {x for x, _ in truth}
        keys = case["span_keys"]
        assert len(keys) == len(set(keys))
        def restore(items):
            pairs = {(keys[pos], cat) for pos,cat in items}
            assert len(pairs) == len(items)
            assert all(type(pos) is int and 0 <= pos < len(keys) and 0 <= cat < len(names) for pos,cat in items)
            return pairs
        for d, row in case["draws"].items():
            base = restore(row["floor"])
            for name, delta in {"floor": [[],[]], **row["edits"]}.items():
                add, remove = map(restore, delta)
                assert not base & add and remove <= base
                pairs = (base - remove) | add
                tp = len(pairs & truth)
                present = {x for x, _ in pairs}
                measure = dict(n=1, tp=tp, fp=len(pairs)-tp, fn=len(truth)-tp,
                               joint=tp / len(truth) if truth else 0,
                               precision=tp / len(pairs) if pairs else 0,
                               location=len(true_spans & present)/len(true_spans) if true_spans else 0)
                subgroup = "confirm" if case["phase"] == "evaluation" else "development"
                for g in ("all", subgroup):
                    totals.setdefault((d,g,name), Counter()).update(measure)
    for (d,g,m), counts in totals.items():
        for k in ("joint","precision","location"):
            counts[k] = round(100 * counts[k] / counts["n"], 5)
        assert dict(counts) == result["scores"][d][g][m], (d,g,m,counts,result["scores"][d][g][m])
    expected = sum(len(vv) for by in result["scores"].values() for vv in by.values())
    assert len(totals) == expected
    print(f"Verified {len(samples)} traces, both draws and {expected} original-span metric rows using official references.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--release", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    check(args.release, args.labels)
