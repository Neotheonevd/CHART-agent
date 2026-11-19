"""Independently check published scores, evidence offsets and receipt totals using the released public kit."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_proofs(node, history):
    if not isinstance(node, dict):
        return
    if {"step", "start", "end", "sha256"} <= node.keys():
        step, l, r = (node[k] for k in ("step","start","end"))
        assert 0 <= step < len(history)
        source = history[step]["content"]
        assert 0 <= l < r <= len(source) and sha256(source[l:r].encode()).hexdigest() == node["sha256"]
    else:
        for child in node.values():
            validate_proofs(child, history)


def checked_scores(official, rows, cases, labels, arm, output):
    predictions = {r["case"]:r["arms"][arm]["decision"] for r in cases}
    by_case = {}
    for group in ("Algorithm-Generated", "Hand-Crafted"):
        subset = [r for r in rows if r["group"] == group]
        lines = []
        for row in subset:
            d = predictions[row["case"]]
            if d is not None:
                lines.append(f"Prediction for {row['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
        output.write_bytes("\n".join(lines).encode())
        with redirect_stdout(io.StringIO()):
            parsed = official.read_predictions(str(output))
        for row in subset:
            case = row["case"]
            old = parsed.get(row["filename"], {})
            raw = predictions[case] or {}
            by_case[case] = {}
            for method, a, s in (("official_text",old.get("predicted_agent"),old.get("predicted_step")),
                                 ("structured_exact",raw.get("agent"),raw.get("step"))):
                agent = a == labels[case]["mistake_agent"]
                step = s is not None and str(s) == labels[case]["mistake_step"]
                by_case[case][method] = dict(agent=agent, step=step, joint=agent and step)
    return by_case


def pairs(cases, first, second, method):
    out = dict(gained=[], lost=[], both_correct=0, both_incorrect=0)
    for row in cases:
        case = row["case"]
        a, b = (item[case][method]["joint"] for item in (first, second))
        if a != b:
            out["gained" if b else "lost"].append(case)
        else:
            out["both_correct" if b else "both_incorrect"] += 1
    return out


def check(results, kit):
    plan = load(results / "PROTOCOL.json")
    audit = load(results / "AUDIT.json")
    assert digest(results / "PROTOCOL.json") == load(results / "PROTOCOL_FROZEN.json")["sha256"] == audit["protocol"]
    assert digest(kit / "inputs/public.json") == plan["public_sha256"]
    assert digest(kit / "inputs/cohort.json") == plan["cohort_sha256"]
    pins = load(kit / "CHECKSUMS.json")
    assert digest(kit / "CHECKSUMS.json") == plan["released_implementation"]
    for path in ("scoring/evaluate.py", "scoring/labels.json"):
        assert pins[path] == digest(kit / path)
    spec = spec_from_file_location("official_who_evaluate", kit / "scoring/evaluate.py")
    official = module_from_spec(spec)
    spec.loader.exec_module(official)
    rows = load(kit / "inputs/cohort.json")
    labels = load(kit / "scoring/labels.json")
    public = load(kit / "inputs/public.json")
    header_ids = set()
    with TemporaryDirectory() as temp:
        output = Path(temp) / "official.txt"
        for draw in (*plan["development"], *plan["prospective"]):
            base = results / draw
            cases = load(base / "per_case.json")
            expected = load(base / "SCORES.json")
            assert load(base / "FROZEN.json")["protocol"] == audit["protocol"]
            assert digest(base / "per_case.json") == audit["draws"][draw]["cases_sha256"]
            assert [r["case"] for r in cases] == [r["case"] for r in rows]
            assert len(set(r["case"] for r in cases)) == expected["n"] == 184
            assert expected["calls"] == sum(r["calls"] for r in cases)
            assert expected["tokens"] == sum(r["tokens"] for r in cases)
            for row in cases:
                validate_proofs(row["proofs"], public[row["case"]]["history"])
                for choice in row["arms"].values():
                    validate_proofs(choice["citation"], public[row["case"]]["history"])
            scores = {}
            for arm in plan["arms"]:
                scores[arm] = checked_scores(official, rows, cases, labels, arm, output)
                assert dict(Counter(r["arms"][arm]["rule"] or "unchanged" for r in cases)) == expected["activations"][arm]
                for group, totals in expected["groups"][arm].items():
                    selected = [r["case"] for r in rows if group in ("all",r["group"],r["phase"])]
                    assert len(selected) == totals["n"]
                    for method in ("official_text","structured_exact"):
                        for key in ("agent","step","joint"):
                            assert sum(scores[arm][c][method][key] for c in selected) == totals[method][key]
            for arm, by_case in scores.items():
                for method in ("official_text","structured_exact"):
                    assert pairs(cases,scores["control"],by_case,method) == expected["paired_vs_control"][arm][method]
                    if arm != "full":
                        assert pairs(cases,by_case,scores["full"],method) == expected["full_vs_removal"][arm][method]
            if draw in plan["prospective"]:
                receipts = load(base / "receipts_hashed.json")
                assert digest(base / "receipts_hashed.json") == audit["physical"][draw]["ledger_sha256"]
                by_id = defaultdict(list)
                for r in receipts:
                    assert r["http_status"] == 200 and r["status"] == "COMPLETE"
                    assert r["response_id_sha256"] not in header_ids
                    header_ids.add(r["response_id_sha256"])
                    assert r["tokens"] == r["usage"]["total_tokens"]
                    by_id[r["case"]].append(r)
                assert set(by_id) == {r["case"] for r in rows}
                for r in cases:
                    fees = by_id[r["case"]]
                    assert [f["ordinal"] for f in fees] == list(range(r["calls"]))
                    assert sum(f["tokens"] for f in fees) == r["tokens"]
                assert len(receipts) == expected["fresh_remote_calls"] == expected["calls"]
            print(draw, "control", expected["groups"]["control"]["all"]["official_text"]["joint"],
                  "full", expected["groups"]["full"]["all"]["official_text"]["joint"], "of", len(rows))
    print("Verified seven arms on four draws, including", len(header_ids), "distinct fresh receipt IDs (hashed).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Extracted WhoWhen-reproduce.zip")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    check(args.results.resolve(), args.kit.resolve())
