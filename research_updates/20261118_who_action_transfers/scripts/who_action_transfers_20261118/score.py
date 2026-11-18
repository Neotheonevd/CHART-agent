"""Open benchmark annotations only after prediction freeze and independent replay."""
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def paired(rows, arm, reference):
    wins, losses = [], []
    for r in rows:
        v, base = r["arms"][arm]["joint"], r["arms"][reference]["joint"]
        if v != base:
            (wins if v else losses).append(r["case"])
    n = len(wins)+len(losses)
    tail = sum(comb(n, k) for k in range(min(len(wins), len(losses))+1)) / 2**n
    return dict(wins=wins, losses=losses, ties=len(rows)-n, exact_two_sided_p=min(1., 2*tail))


def score():
    rows = s.verify_protocol()
    audit = s.load(s.OUT/"AUDIT.json")
    assert audit["passed"] and audit["verified_single_entry"] == 184
    assert s.sha(s.OUT/"PREDICTIONS.json") == audit["predictions_sha256"]
    assert all(s.sha(s.OUT/k) == v for k, v in s.load(s.OUT/"PREDICTIONS_FROZEN.json").items())
    records = s.load(s.OUT/"PREDICTIONS.json")
    source = {r["case"]: r for r in s.load(s.B.FACTS/"COHORT.json")}
    root = s.B.ARCHIVE/"runs/who_indexed_full184_20261116_01"
    path = root/"code_snapshot/evaluate.py"
    assert s.sha(path) == s.load(root/"PROTOCOL.json")["code"]["evaluate.py"]
    spec = importlib.util.spec_from_file_location("action_transfer_benchmark_scorer", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    measured = {}
    for row, record in zip(rows, records, strict=True):
        cid = row["case"]
        assert record["case"] == cid and s.sha(source[cid]["source"]) == source[cid]["source_sha256"]
        measured[cid] = dict(case=cid, group=row["group"], phase=row["phase"], arms={})
    for arm in s.entry.ARMS:
        for group in ("Hand-Crafted", "Algorithm-Generated"):
            cases = [(r, v) for r, v in zip(rows, records, strict=True) if r["group"] == group]
            lines = []
            for r, v in cases:
                pred = v["arms"][arm]["decision"]
                if pred:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {pred['agent']}\nStep Number: {pred['step']}\n")
            export = s.OUT/f"OFFICIAL_{arm}_{group}.txt"
            export.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                parsed = official.read_predictions(str(export))
            parents = {Path(source[r["case"]]["source"]).parent for r, _ in cases}
            parent, = parents
            for r, v in cases:
                cid = r["case"]
                gold = official.read_actual_data(source[cid]["source"])
                assert None not in gold
                val = parsed.get(r["filename"], {})
                who, step = val.get("predicted_agent") == gold[0], val.get("predicted_step") == gold[1]
                measured[cid]["arms"][arm] = dict(agent=who, step=step, joint=who and step,
                    changed=v["arms"][arm]["status"] == "committed")
            with redirect_stdout(io.StringIO()):
                official_scores = official.evaluate_accuracy(parsed, str(parent), len(cases))
            for k, rate in zip(("agent", "step"), official_scores, strict=True):
                assert round(rate*len(cases)/100) == sum(measured[r["case"]]["arms"][arm][k] for r, _ in cases)
    groups = {"all": list(measured.values())}
    groups.update({group:[v for v in measured.values() if v["group"] == group] for group in ("Hand-Crafted","Algorithm-Generated")})
    summaries = {}
    for group, items in groups.items():
        summaries[group] = dict(n=len(items), arms={a:{k:sum(r["arms"][a][k] for r in items)
                                      for k in ("agent","step","joint","changed")} for a in s.entry.ARMS},
                                 paired={a:paired(items,"full",a) for a in s.entry.ARMS if a != "full"})
    control = summaries["all"]["arms"]["control"]
    earlier = s.load(s.CONTROL/"AUDIT.json")
    assert (control["agent"], control["step"], control["joint"]) == (earlier["n_agent"],earlier["n_step"],earlier["n_joint"])
    aligned = {r["case"]:r for r in s.load(s.B.PROJECT/"runs/who_graph_deployment184_20261118_01/SCORES.json")["per_case"]}
    assert all(all(v["arms"]["control"][k] == aligned[c]["arms"]["stop_at_trigger"][k]
                   for k in ("agent","step","joint")) for c,v in measured.items())
    impact = Counter()
    for r in records:
        a = r["arms"]["full"]
        if a["status"] == "committed":
            witness = s.rule.select(r["proof"], "full")
            actual = measured[r["case"]]["arms"]
            outcome = "gain" if actual["full"]["joint"] else "loss" if actual["control"]["joint"] else "both_wrong"
            impact[witness["chain"]["kind"]+"_"+outcome] += 1
    report = dict(passed=True, summary=summaries, full_change_outcomes=dict(impact), per_case=list(measured.values()),
                  official_scorer_sha256=s.sha(path), audit_sha256=s.sha(s.OUT/"AUDIT.json"),
                  predictions_sha256=audit["predictions_sha256"], new_paid_calls=0, historical_public_development=True)
    s.save(s.OUT/"SCORES.json", report)
    s.save(s.OUT/"DONE.json", dict(passed=True, scores=s.sha(s.OUT/"SCORES.json"), audit=report["audit_sha256"]))
    print(json.dumps(dict(summary=summaries, full_change_outcomes=impact)))


if __name__ == "__main__":
    score()
