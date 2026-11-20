"""Score sealed, audited source-coordinate corrections with the archived official parser."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def official_predictions(out, rows, records):
    parser = s.N.SOURCE["indexed"] / "code_snapshot/evaluate.py"
    assert s.sha(parser) == s.load(s.N.SOURCE["indexed"] / "PROTOCOL.json")["code"]["evaluate.py"]
    spec = importlib.util.spec_from_file_location("who_location_official_parser", parser)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    outputs = {arm: {} for arm in s.rule.ARMS}
    for arm, output in outputs.items():
        for group in ("Algorithm-Generated", "Hand-Crafted"):
            selected = [(r, p) for r, p in zip(rows, records, strict=True) if r["group"] == group]
            lines = []
            for row, prediction in selected:
                d = prediction["arms"][arm]["decision"]
                if d:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            file = out / f"OFFICIAL_{arm}_{group}.txt"
            file.write_text("\n".join(lines), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                parsed = official.read_predictions(str(file))
            output.update({r["case"]: parsed.get(r["filename"], {}) for r, _ in selected})
    return outputs, s.sha(parser)


def paired(records, arm, control):
    wins = [r["case"] for r in records if r["arms"][arm]["joint"] and not r["arms"][control]["joint"]]
    losses = [r["case"] for r in records if r["arms"][control]["joint"] and not r["arms"][arm]["joint"]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, i) for i in range(min(len(wins), len(losses)) + 1)) / 2**n
    return dict(wins=wins, losses=losses, ties=len(records)-n, exact_two_sided_p=min(1.0, 2*tail))


def summarize(records):
    metrics = ("agent", "step", "joint", "parsed", "calls", "tokens")
    return dict(n=len(records), eligible=sum(r["eligible"] for r in records),
                signatures=dict(Counter(r["signature"] for r in records if r["eligible"])),
                arms={a: {k: sum(r["arms"][a][k] for r in records) for k in metrics} for a in s.rule.ARMS},
                revisions={a: dict(Counter(r["revisions"][a] for r in records if r["revisions"][a])) for a in s.rule.ARMS},
                full_vs={a: paired(records, "full", a) for a in s.rule.ARMS if a != "full"},
                arms_vs_reference={a: paired(records, a, "reference") for a in s.rule.ARMS if a != "reference"})


def main(out):
    rows = s.verify(out)
    assert s.load(out / "PREDICTIONS_FROZEN.json") == {
        n: s.sha(out / n) for n in ("PROTOCOL.json", "TRAINED_COMPONENT.json", "PREDICTIONS.json")}
    audit = s.load(out / "OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"] == s.sha(out / "PREDICTIONS.json")
    predictions = s.load(out / "PREDICTIONS.json")
    assert [r["case"] for r in rows] == [p["case"] for p in predictions]
    parsed, pin = official_predictions(out, rows, predictions)
    sources = {r["case"]: r for r in s.load(s.B.FACTS / "COHORT.json")}
    parent = {r["case"]: r for r in s.load(s.B.DEFAULT / "SCORES.json")["per_case"]}
    scored = []
    for row, item in zip(rows, predictions, strict=True):
        cid = row["case"]
        src = sources[cid]
        assert s.sha(src["source"]) == src["source_sha256"]
        truth = s.load(src["source"])
        charges = item["parent"]["charges"]
        base = item["arms"]["reference"]["decision"]
        arms, revisions = {}, {}
        for arm in s.rule.ARMS:
            val = parsed[arm][cid]
            who = val.get("predicted_agent") == str(truth["mistake_agent"])
            when = val.get("predicted_step") == str(truth["mistake_step"])
            arms[arm] = dict(agent=who, step=when, joint=who and when, parsed=bool(val),
                             calls=1+len(charges), tokens=item["seed_charge"]["tokens"]+sum(c["tokens"] for c in charges))
            decision = item["arms"][arm]["decision"]
            change = None
            if decision != base:
                assert item["eligible"] and item["arms"][arm]["citation"] and item["arms"][arm]["status"] == "committed"
                changed = [k for k in ("agent", "step") if base[k] != decision[k]]
                change = "+".join(changed)
            else:
                assert item["arms"][arm]["citation"] is None
            revisions[arm] = change
        assert all(parent[cid]["arms"]["terminal_routed"][k] == v for k, v in arms["reference"].items())
        if row["phase"] == "calibration":
            assert item["arms"]["full"] == item["arms"]["without_component_experience"]
        scored.append(dict(case=cid, group=row["group"], phase=row["phase"], eligible=item["eligible"],
                           signature=(item["located"] or {}).get("signature"), originally_consistent=item["actors_match"],
                           revisions=revisions, arms=arms))
    groups = {"all": scored}
    for field, values in (("phase", ("calibration", "evaluation")), ("group", ("Algorithm-Generated", "Hand-Crafted"))):
        groups.update({v: [r for r in scored if r[field] == v] for v in values})
    summaries = {k: summarize(v) for k, v in groups.items()}
    for metrics in summaries["all"]["arms"].values():
        assert (metrics["calls"], metrics["tokens"]) == (audit["calls"], audit["tokens"])
    report = dict(passed=True, summary=summaries, per_case=scored, official_parser_sha256=pin,
                  audit_sha256=s.sha(out / "OFFLINE_AUDIT.json"), predictions_sha256=audit["predictions_sha256"],
                  trained_sha256=s.sha(out / "TRAINED_COMPONENT.json"), protocol_sha256=audit["protocol_sha256"],
                  development_only=True, shared_model_draws=True, new_calls=0, actual_historical_cost_cny=None)
    s.save(out / "SCORES.json", report)
    s.save(out / "DONE.json", dict(passed=True, score_sha256=s.sha(out / "SCORES.json"), audit_sha256=report["audit_sha256"]))
    print(json.dumps(dict(joint={g: {a: m["joint"] for a, m in x["arms"].items()} for g, x in summaries.items()},
                          revisions=summaries["all"]["revisions"], vs_reference=summaries["all"]["full_vs"]["reference"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=s.OUT)
    main(parser.parse_args().out.resolve())
