"""Verify indexed GAIA experiments or reproduce a conditional final draw from public traces."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indexed_policy as policy
from location_protocol import mapped_pairs

INDEXED = ("indexed", "indexed_no_endpoint", "indexed_local")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def bundle(folder):
    p = read(folder/"PROTOCOL.json")
    assert sha(folder/"PROTOCOL.json") == read(folder/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["public_index_sha256"] == sha(folder/"PUBLIC_INDEX.json")
    for name in ("indexed_policy.py", "location_protocol.py"):
        h, = (v for k,v in p["code"].items() if k.endswith("/" + name))
        assert sha(HERE/name) == h
    manifest = read(folder/"PUBLIC_INDEX.json")
    rows = {r["case"]:r for r in p["cases"]}
    assert set(manifest["cases"]) == set(rows) and len(rows) == 117
    return p, manifest, rows


def raw_case(trace_folder, row, manifest):
    case = row["case"]
    desc = manifest["cases"][case]
    assert digest(desc) == row["indexed_input"]
    return desc, policy.public_events((trace_folder/(case+".json")).read_bytes(), row["raw_blob"])


def prepared(desc, events, tax, mode, row):
    req, atoms, _ = policy.materialize(desc, events, tax, mode)
    body = dict(model="deepseek-flash", messages=req["messages"], stream=False, temperature=0, max_tokens=4096,
                response_format={"type":"json_object"}, thinking={"type":"disabled"})
    reserve = len(canonical(req["messages"])) + 256 + 4096
    assert digest(body) == row["requests"][mode]["hash"] and reserve == row["requests"][mode]["reserve"]
    return req, body, reserve, atoms


def gold_pairs(labels, case, rec, categories, patch):
    path = labels/(case+".json")
    if not path.is_file():
        path = labels/(rec["reference_case"]+".json")
    data = path.read_bytes()
    assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == rec["label_blob"]
    if rec["reference_case"] == patch["case"]:
        pos = patch["deleted_byte_index"]
        assert data[pos:pos+1] == b"," and hashlib.sha256(data).hexdigest() == patch["original_sha256"]
        data = data[:pos] + data[pos+1:]
        assert hashlib.sha256(data).hexdigest() == patch["effective_sha256"]
    def normal(s):
        raw = s.lower().strip(); compact = raw.replace(" ", "")
        for c in categories:
            if compact == c.lower().replace(" ", ""):
                return c
        return next((c for c in categories if compact and compact in c.lower().replace(" ", "")), raw)
    result = {(e["location"], normal(e["category"])) for e in json.loads(data)["errors"]}
    assert result == set(map(tuple, rec["gold_pairs"]))
    return result


def measurement(gold, pred):
    pred = set(map(tuple, pred))
    correct = len(gold & pred)
    locations = {s for s, _ in gold}; proposed = {s for s, _ in pred}
    return (correct/len(gold) if gold else 0, correct/len(pred) if pred else 0,
            len(locations & proposed)/len(locations) if locations else 0, {c for _, c in gold}, {c for _, c in pred})


def averages(samples, categories):
    weighted = total = 0
    for c in categories:
        count = sum(c in s[3] for s in samples)
        attempts = sum(c in s[4] for s in samples)
        if count:
            hits = sum(c in s[3] and c in s[4] for s in samples)
            weighted += 2 * hits * count / (count + attempts)
            total += count
    return dict(location_category_joint=sum(s[0] for s in samples)/len(samples),
                pair_precision=sum(s[1] for s in samples)/len(samples), location_accuracy=sum(s[2] for s in samples)/len(samples),
                weighted_category_f1=weighted/total if total else 0)


def verify(args):
    p, idx, rows = bundle(args.experiment)
    get = lambda n: read(args.experiment/n)
    sealed = get("FROZEN.json")
    for name,h in sealed.items():
        assert sha(args.experiment/name) == h
    scores, labels = get("SCORES.json"), get("CASES.json")
    assert sha(args.experiment/"CASES.json") == scores["coordinates_sha256"]
    assert sealed["PREDICTIONS.json"] == scores["predictions_sha256"] and sealed["PROTOCOL.json"] == scores["protocol_sha256"]
    raw, predictions, activity = get("INDEXED_VERDICTS.json"), get("PREDICTIONS.json"), get("ACTIVITY.json")
    meter = get("RECEIPTS_HASHED.json")
    ids, physical, tokens, percase = set(), Counter(), Counter(), {}
    checks = Counter()
    for draw, ledger in meter["draws"].items():
        assert set(ledger) == {s["hash"] for r in rows.values() for s in r["requests"].values()}
        for rec in ledger.values():
            physical[rec["status"]] += 1
            if rec["status"] == "COMPLETE":
                assert rec["response_id_sha"] and rec["response_id_sha"] not in ids and rec["response"]
                ids.add(rec["response_id_sha"])
                assert rec["prompt"] + rec["completion"] == rec["tokens"] and rec["model"] == p["model"]
                tokens.update(prompt_tokens=rec["prompt"], completion_tokens=rec["completion"], total_tokens=rec["tokens"])
    assert physical == scores["physical_status"] and all(v == meter["known"][k] == scores["known"][k] for k,v in tokens.items())
    for case, row in rows.items():
        desc, ev = raw_case(args.traces, row, idx)
        truth = gold_pairs(args.labels, case, labels[case], scores["canonical_categories"], scores["malformed_label"])
        for arm in INDEXED:
            _, _, _, atoms = prepared(desc, ev, idx["taxonomy"], arm, row)
            checks["distinct_indexed_requests_rebuilt"] += 1
            for draw in p["draws"]:
                for variant in (["full", *p["same_reply_indexed_ablations"]] if arm == "indexed" else ["full"]):
                    key = arm if variant == "full" else arm + "_" + variant
                    decision, actions, rejection = policy.decide(desc, ev, idx["taxonomy"], arm, raw[case][draw][arm], variant)
                    checked = activity[case][draw][key]
                    assert decision == list(map(tuple, predictions[case][draw][key])) and actions == checked["accepted"] and rejection == checked["rejected"]
                    if variant == "full":
                        for a in actions:
                            for i in [a["at"], *a["supports"]]:
                                obs = atoms[i]
                                assert obs["text"] == ev[obs["node"]]["content"][obs["start"]:obs["end"]]
                                checks["accepted_source_references"] += 1
                    checks["indexed_decisions_replayed"] += 1
        for draw in p["draws"]:
            for arm in p["arms"]:
                ledger = meter["draws"][draw][row["requests"][arm]["hash"]]
                prefix = row["peer_prefix_tokens"] if arm == "peer" else row["prefix_tokens"]
                assert activity[case][draw][arm]["logical_known_tokens"] == prefix + ledger["tokens"]
                assert prefix + ledger["tokens"] + ledger["unreported_reserve"] <= p["logical_token_cap"]
            for arm, pairs in {**predictions[case]["archives"], **predictions[case][draw]}.items():
                assert len(pairs) == len(set(map(tuple,pairs)))
                projections, _ = mapped_pairs(pairs, desc, ev)
                percase[("native",draw,case,arm)] = measurement(truth,pairs)
                percase[("mapped",draw,case,arm)] = measurement(truth,projections)
    for view, draws in scores["views"].items():
        for draw, groups in draws.items():
            subsets = {"all": list(rows), **p["folds"],
                "official_unpatched_116": [c for c,r in rows.items() if r["reference_case"] != scores["malformed_label"]["case"]],
                "seven_complete": [c for c in rows if all(activity[c][draw][m]["status"] == "COMPLETE" for m in p["arms"])]}
            for fold, result in groups.items():
                cases = subsets[fold]
                assert len(cases) == result["n"]
                for arm, reported in result["scores"].items():
                    actual = averages([percase[(view,draw,c,arm)] for c in cases], scores["canonical_categories"])
                    for k, val in actual.items():
                        assert math.isclose(val, reported[k], abs_tol=1e-12), (view,draw,fold,arm,k,val,reported[k])
                    checks["aggregate_rows_regraded"] += 1
                for key, diff in result["contrasts"].items():
                    l,r = key.split("_minus_")
                    changes = {c: percase[view,draw,c,l][0] - percase[view,draw,c,r][0] for c in cases}
                    assert {c for c,x in changes.items() if x > 0} == set(diff["wins"])
                    assert {c for c,x in changes.items() if x < 0} == set(diff["losses"])
                    assert math.isclose(sum(changes.values())/len(changes), diff["joint_delta"], abs_tol=1e-12)
    passed = all(scores["views"]["native"][d][f]["scores"]["indexed"]["location_category_joint"] > scores["views"]["native"][d][f]["scores"]["schema"]["location_category_joint"]
        and scores["views"]["native"][d][f]["scores"]["indexed"]["pair_precision"] >= scores["views"]["native"][d][f]["scores"]["schema"]["pair_precision"]
        for d in p["draws"] for f in ("all", "confirm"))
    assert passed == scores["primary_advance"]
    return dict(passed=True, traces=len(rows), official_label_files=len(labels), receipts=sum(physical.values()), unique_complete_ids=len(ids),
                primary_advance=passed, **checks, scores_sha256=sha(args.experiment/"SCORES.json"))


def fresh(args):
    from transport import HTTPConfig, HTTPDiagnosisProvider
    p, idx, rows = bundle(args.experiment)
    selected = list(rows) if args.case == "all" else [args.case]
    if any(c not in rows for c in selected):
        raise ValueError("Unknown case ID")
    pin, folder = sha(args.experiment/"PROTOCOL.json"), args.out
    spec = dict(protocol=pin, arm=args.arm, cases=selected)
    initialized = folder/"FRESH_PROTOCOL.json"
    if initialized.exists():
        if spec != read(initialized):
            raise ValueError("Different protocol or case set in the destination")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError("Use an empty output directory")
        with initialized.open("x", encoding="utf8") as stream:
            json.dump(spec,stream,indent=2)
    outcomes, statuses, totals = {}, Counter(), Counter()
    for c in selected:
        row = rows[c]
        desc, ev = raw_case(args.traces,row,idx)
        req, body, reserve, _ = prepared(desc, ev, idx["taxonomy"], args.arm, row)
        case_dir = folder/c; ledger = case_dir/"api.json"
        if not ledger.exists():
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raise ValueError("Set DEEPSEEK_API_KEY before a fresh draw")
            client = HTTPDiagnosisProvider(HTTPConfig(dry_run=False, max_calls=1, max_output_tokens=4096, max_total_tokens=reserve,
                model="deepseek-flash", timeout_seconds=120, journal_path=str(ledger), retain_response_body=True, response_mode="json_object"))
            assert client.prepare(req) == (body, reserve)
            try:
                client.generate(req)
            except (ValueError, RuntimeError):
                if not ledger.exists() or not read(ledger).get("receipts"):
                    raise
        record, = read(ledger)["receipts"]
        assert record["request_hash"] == digest(body) and not record["automatic_retry"]
        answer = {}
        if record["status"] == "COMPLETE":
            response = case_dir/record["wire_response_file"]
            assert sha(response) == record["response_sha256"]
            wire = read(response)
            assert wire["id"] == record["response_id"] and wire["usage"]["total_tokens"] == record["usage"]["total_tokens"]
            totals["known_tokens"] += record["usage"]["total_tokens"]
            if record.get("output_valid",True):
                answer = json.loads(wire["choices"][0]["message"]["content"])
                assert digest(answer) == record["parsed_response_hash"]
        else:
            totals["unreported_reserved_tokens"] += record["reserved_tokens"]
        status = record["status"]
        statuses[status] += 1
        pairs, _, _ = policy.decide(desc,ev,idx["taxonomy"],args.arm,answer)
        outcomes[c] = pairs
    save(folder/"PREDICTIONS.json",outcomes)
    save(folder/"FROZEN.json",dict(predictions=sha(folder/"PREDICTIONS.json"), protocol=pin))
    result = dict(physical_cases=len(outcomes), statuses=dict(statuses), **totals, actual_cny=None)
    if args.labels:
        scores, cases = read(args.experiment/"SCORES.json"), read(args.experiment/"CASES.json")
        samples = [measurement(gold_pairs(args.labels,c,cases[c],scores["canonical_categories"],scores["malformed_label"]),outcomes[c]) for c in selected]
        result["metrics"] = averages(samples, scores["canonical_categories"])
    save(folder/"SUMMARY.json",result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for mode in ("verify", "request", "fresh"):
        parser = sub.add_parser(mode)
        parser.add_argument("--experiment",type=Path,default=HERE.parent)
        parser.add_argument("--traces",type=Path,required=True,help="Official benchmarking/data/GAIA directory")
        if mode != "request":
            parser.add_argument("--labels",type=Path,required=mode=="verify",help="Official benchmarking/processed_annotations_gaia directory")
        if mode != "verify":
            parser.add_argument("--case",required=True,help="Trace ID (or all for fresh)")
            parser.add_argument("--arm",choices=INDEXED,default="indexed")
            parser.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    if args.command == "request":
        _, idx, rows = bundle(args.experiment)
        row = rows[args.case]; desc, events = raw_case(args.traces,row,idx)
        _, body, _, _ = prepared(desc,events,idx["taxonomy"],args.arm,row)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("xb") as stream:
            stream.write(canonical(body))
        result = dict(case=args.case,request_sha256=sha(args.out))
    else:
        result = verify(args) if args.command == "verify" else fresh(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
