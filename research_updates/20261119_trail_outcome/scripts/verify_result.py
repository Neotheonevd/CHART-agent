"""Offline verification of published coordinates with Python's standard library."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-12), (a, b)


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def render(value):
    if isinstance(value, str):
        try:
            inner = json.loads(value)
        except ValueError:
            return value
        return inner if isinstance(inner, str) else render(inner)
    if isinstance(value, list):
        return "\n\n".join(map(render, value))
    if isinstance(value, dict):
        return "\n".join(str(k) + ":\n" + render(v) for k, v in value.items())
    return str(value)


def official_events(raw, expected_blob):
    data = raw.read_bytes()
    assert git_blob(data) == expected_blob
    todo = list(json.loads(data)["spans"])
    seen = []
    while todo:
        s = todo.pop()
        todo.extend(s.get("child_spans", []))
        a = s.get("span_attributes", {})
        if ("input.value" in a or "output.value" in a) and a.get("openinference.span.kind"):
            text = render({k: a[k] for k in ("input.value", "output.value", "tool.name", "tool.description", "tool.parameters") if k in a})
            seen.append((s["timestamp"], s["span_id"], text))
    return [dict(span_id=sid, content=text) for _, sid, text in sorted(seen)]


def verify(folder, public_events=None, official_traces=None, labels=None):
    p = read(folder / "PROTOCOL.json")
    score = read(folder / "SCORES.json")
    frozen = read(folder / "FROZEN.json")
    for name in ("PROTOCOL.json", "ACTIVITY.json", "RECEIPTS_HASHED.json"):
        assert sha(folder / name) == frozen[name]
    assert frozen["PROTOCOL.json"] == read(folder / "PROTOCOL_FROZEN.json")["sha256"] == score["protocol_sha256"]
    assert sha(folder / "CASES.json") == score["coordinates_sha256"]
    assert score["predictions_sha256"] == frozen["PREDICTIONS.json"]
    records = {r["case"]: r for r in read(folder / "CASES.json")}
    rows = {r["case"]: r for r in p["cases"]}
    assert len(records) == len(rows) == 117 and set(rows) == set(records)
    activity = read(folder / "ACTIVITY.json")
    receipts = read(folder / "RECEIPTS_HASHED.json")
    required = {v["hash"] for row in rows.values() for v in row["requests"].values()}
    assert set(receipts) == required and len(required) == p["physical_requests"]
    response_ids = [v["response_id_sha"] for v in receipts.values() if v["status"] == "COMPLETE"]
    assert len(set(response_ids)) == len(response_ids) and None not in response_ids
    assert Counter(v["status"] for v in receipts.values()) == score["usage"]["status"]
    assert sum(v["tokens"] for v in receipts.values()) == score["usage"]["usage"]["total_tokens"]
    complete = [c for c in rows if all(activity[c][m]["status"] == "COMPLETE" for m in p["arms"])]
    patch = score["original_cli_sensitivity"]
    folds = {"all": list(rows), **p["folds"], "four_calls_complete": complete,
             "official_unpatched_116": [c for c in rows if rows[c]["reference_case"] != patch["skipped"]]}
    per_case = {}
    changes = 0
    for case, r in records.items():
        gold = set(map(tuple, r["label_pairs"]))
        if labels:
            source = labels / (case + ".json")
            if not source.exists():
                source = labels / (r["reference_case"] + ".json")
            data = source.read_bytes()
            assert git_blob(data) == r["label_git_blob"]
            if r["reference_case"] == patch["skipped"]:
                idx = patch["deleted_byte"]
                assert data[idx:idx+1] == b"," and hashlib.sha256(data).hexdigest() == patch["source_sha256"]
                data = data[:idx] + data[idx+1:]
                assert hashlib.sha256(data).hexdigest() == patch["effective_sha256"]
            def normalized(s):
                raw = s.lower().strip()
                compact = raw.replace(" ", "")
                for cat in score["official_categories"]:
                    if compact == cat.lower().replace(" ", ""):
                        return cat
                return next((cat for cat in score["official_categories"] if compact and compact in cat.lower().replace(" ", "")), raw)
            assert gold == {(e["location"], normalized(e["category"])) for e in json.loads(data)["errors"]}
        per_case[case] = {}
        for arm, val in r["arms"].items():
            pred = set(map(tuple, val["pairs"]))
            assert len(pred) == len(val["pairs"])
            matched = len(gold & pred)
            joint = matched / len(gold) if gold else 0
            precision = matched / len(pred) if pred else 0
            close(joint, val["joint"])
            close(precision, val["pair_precision"])
            gl, pl = {v[0] for v in gold}, {v[0] for v in pred}
            per_case[case][arm] = (joint, precision, len(gl & pl) / len(gl) if gl else 0, {v[1] for v in gold}, {v[1] for v in pred})
            if arm not in p["arms"]:
                continue
            reg = rows[case]["requests"][arm]
            receipt = receipts[reg["hash"]]
            assert rows[case]["prefix_tokens"] + receipt["tokens"] + receipt["reserved_if_unreported"] <= p["logical_token_cap"]
            assert activity[case][arm]["tokens"] == receipt["tokens"]
            expected = set(map(tuple, r["arms"]["draft"]["pairs"]))
            for edit in activity[case][arm]["accepted"]:
                pair = tuple(edit["pair"])
                if edit["op"] == "add":
                    assert pair not in expected
                    expected.add(pair)
                else:
                    assert edit["op"] == "drop" and pair in expected
                    expected.remove(pair)
                changes += 1
            assert expected == pred
    for group, ids in folds.items():
        if not ids:
            continue
        v = score["groups"][group]
        assert len(ids) == v["n"]
        for arm, measured in v["scores"].items():
            samples = [per_case[c][arm] for c in ids]
            for i, m in enumerate(("location_category_joint", "pair_precision", "location_accuracy")):
                close(sum(s[i] for s in samples) / len(samples), measured[m])
            weighted = support = 0
            for cat in score["official_categories"]:
                tp = sum(cat in s[3] & s[4] for s in samples)
                valid = sum(cat in s[3] for s in samples)
                predicted = sum(cat in s[4] for s in samples)
                if valid + predicted:
                    weighted += 2 * tp * valid / (valid + predicted)
                support += valid
            close(weighted / support if support else 0, measured["weighted_category_f1"])
        for names, contrast in v["contrasts"].items():
            a, b = names.split("_minus_")
            win = [c for c in ids if per_case[c][a][0] > per_case[c][b][0]]
            lose = [c for c in ids if per_case[c][a][0] < per_case[c][b][0]]
            assert set(win) == set(contrast["wins"]) and set(lose) == set(contrast["losses"])
            assert len(ids) - len(win) - len(lose) == contrast["ties"]
            for i, key in ((0, "joint_delta"), (1, "precision_delta")):
                close(sum(per_case[c][a][i] - per_case[c][b][i] for c in ids) / len(ids), contrast[key])
    evidence_file = folder / "WITNESSES.json"
    verified_quotes = 0
    if public_events or official_traces:
        witnesses = read(evidence_file)
        for case, item in rows.items():
            if official_traces:
                e = official_events(official_traces / (case + ".json"), item["raw_blob"])
                assert len(e) == item["nodes"]
            else:
                ep = public_events / item["events"]
                assert sha(ep) == item["events_sha256"]
                e = read(ep)
            for w in witnesses[case]:
                tag, begin, end = w["handle"].split(".")
                node = e[int(tag[1:])]
                assert node["span_id"] == w["span"] and int(begin) <= w["start"] < w["end"] <= int(end)
                assert any(a["op"] == w["op"] and a["pair"] == [w["span"], w["category"]] and a["handle"] == w["handle"]
                           and a["offset"] == w["start"] for a in activity[case][w["arm"]]["accepted"])
                quote = node["content"][w["start"]:w["end"]]
                assert hashlib.sha256(quote.encode()).hexdigest() == w["sha256"]
                verified_quotes += 1
        assert verified_quotes == changes
    return dict(traces=len(records), physical_receipts=len(receipts), unique_complete_response_ids=len(response_ids),
                arms_checked=len(next(iter(records.values()))["arms"]), folds_checked=len(score["groups"]), accepted_edits=changes,
                source_quotes_verified=verified_quotes, official_label_files_verified=len(rows) if labels else 0,
                official_trace_files_verified=len(rows) if official_traces else 0, scores_sha256=sha(folder / "SCORES.json"), passed=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--public-events", type=Path, help="root containing the pinned public/000.json…116.json event files")
    p.add_argument("--official-traces", type=Path, help="TRAIL's benchmarking/data/GAIA directory")
    p.add_argument("--labels", type=Path, help="TRAIL's benchmarking/processed_annotations_gaia directory")
    args = p.parse_args()
    print(json.dumps(verify(args.directory, args.public_events, args.official_traces, args.labels)))
