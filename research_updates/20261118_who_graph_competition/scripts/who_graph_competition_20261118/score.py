"""Use official who/when outputs only after all full and incomplete paths are frozen."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def official(out, rows, predictions, pairs):
    path = s.N.SOURCE["indexed"] / "code_snapshot/evaluate.py"
    assert s.sha(path) == s.load(s.N.SOURCE["indexed"] / "PROTOCOL.json")["code"]["evaluate.py"]
    spec = importlib.util.spec_from_file_location("competing_graph_official", path)
    official_scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official_scorer)
    diagnostic = ("allowed_seed", "allowed_indexed")
    names = (*s.ARMS, "independent", *diagnostic)
    outputs = {name: {} for name in names}
    for group in ("Algorithm-Generated", "Hand-Crafted"):
        selected = [(r, p, q) for r, p, q in zip(rows, predictions, pairs, strict=True) if r["group"] == group]
        for name in names:
            lines = []
            for row, pred, pair in selected:
                if name in diagnostic:
                    candidate = pair[name.removeprefix("allowed_")]
                    value = ({"predicted_agent": candidate["agent"], "predicted_step": str(candidate["step"])} if candidate else None)
                else:
                    value = (pred["independent"] if name == "independent" else pred["arms"][name])["parsed"]
                if value:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {value['predicted_agent']}\nStep Number: {value['predicted_step']}\n")
            prefix = "DIAGNOSTIC" if name in diagnostic else "OFFICIAL"
            file = out / f"{prefix}_{name}_{group}.txt"
            file.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                got = official_scorer.read_predictions(str(file))
            outputs[name].update({row["case"]: got.get(row["filename"]) for row, _, _ in selected})
    return outputs, s.sha(path)


def grade(value, truth):
    val = value or {}
    who = val.get("predicted_agent") == str(truth["mistake_agent"])
    when = val.get("predicted_step") == str(truth["mistake_step"])
    return dict(agent=who, step=when, joint=who and when, parsed=bool(val))


def paired(rows, first, control):
    wins = [r["case"] for r in rows if r["arms"][first]["joint"] and not r["arms"][control]["joint"]]
    losses = [r["case"] for r in rows if r["arms"][control]["joint"] and not r["arms"][first]["joint"]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, j) for j in range(min(len(wins), len(losses)) + 1)) / 2**n
    return dict(wins=wins, losses=losses, ties=len(rows)-n, exact_two_sided_p=min(1.0, 2*tail))


def summarize(rows):
    keys = ("agent","step","joint","parsed","calls","tokens")
    metrics = {arm:{k:sum(r["arms"][arm][k] for r in rows) for k in keys} for arm in (*s.ARMS,"previous_terminal")}
    unresolved = [r for r in rows if r["independent"]["status"] == "unavailable_reader"]
    known = [r for r in rows if r["independent"]["status"] != "unavailable_reader"]
    known_joint = sum(r["independent"]["joint"] for r in known)
    low = known_joint + sum(r["independent"]["seed_hit"] and r["independent"]["challenger_hit"] for r in unresolved)
    high = known_joint + sum(r["independent"]["seed_hit"] or r["independent"]["challenger_hit"] for r in unresolved)
    return dict(n=len(rows), arms=metrics, full_vs={a:paired(rows,"full",a) for a in (*s.ARMS,"previous_terminal") if a!="full"},
                prefix_vs_old=paired(rows,"three_stage","three_stage_old_geometry"),
                graph_mechanisms={v:dict(with_path=sum(r["graph"][v]["path"] for r in rows),
                    verdicts=dict(Counter(r["graph"][v]["status"] for r in rows)),
                    selected=dict(Counter(r["graph"][v]["side"] or "abstain" for r in rows)),
                    changed_direct=sum(r["graph"][v]["changed_direct"] for r in rows)) for v in s.VARIANTS},
                restored_edges=dict(sum((Counter(r["restored"]) for r in rows), Counter())),
                traces_with_restored_edges=sum(bool(r["restored"]) for r in rows),
                traces_gaining_a_path_against_old_geometry=[r["case"] for r in rows if r["graph"]["full"]["path"] and not r["graph"]["old_geometry"]["path"]],
                traces_losing_a_path_against_old_geometry=[r["case"] for r in rows if r["graph"]["old_geometry"]["path"] and not r["graph"]["full"]["path"]],
                independent=dict(known_n=len(known), known_joint=known_joint, unavailable_n=len(unresolved),
                    unavailable_joint_by_candidate={"seed":sum(r["independent"]["seed_hit"] for r in unresolved),
                        "challenger":sum(r["independent"]["challenger_hit"] for r in unresolved)},
                    candidate_bounds=[low, high], measured_full_joint=None if unresolved else known_joint,
                    completed_calls_including_seeds=sum(r["independent"]["calls"] for r in rows),
                    completed_logical_tokens=sum(r["independent"]["tokens"] for r in rows),
                    statuses=dict(Counter(r["independent"]["status"] for r in rows))))


def main(out):
    rows = s.verify(out)
    graphs, pairs = s.frozen_plans(out)
    pins = s.load(out/"PREDICTIONS_FROZEN.json")
    assert all(s.sha(out/name) == d for name, d in pins.items())
    audit = s.load(out/"OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["prediction_sha256"] == s.sha(out/"PREDICTIONS.json")
    predictions = s.load(out/"PREDICTIONS.json")
    exports, parser_pin = official(out, rows, predictions, pairs)
    old = {r["case"]:r for r in s.load(s.h.OLD/"SCORES.json")["per_case"]}
    reference = {r["case"]:r for r in s.load(s.B.DEFAULT/"SCORES.json")["per_case"]}
    sources = {r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    previous = s.load(s.N.OUT/"SCORES.json")["summary"]["all"]["new_cover_cases"]
    data = []
    for row, pred, graph, pair in zip(rows, predictions, graphs, pairs, strict=True):
        cid = row["case"]
        assert cid == pred["case"] == pair["case"] == graph["case"] and s.sha(sources[cid]["source"]) == sources[cid]["source_sha256"]
        truth = s.load(sources[cid]["source"])
        arms = {}
        for arm in s.ARMS:
            value = exports[arm][cid]
            assert value == pred["arms"][arm]["parsed"]
            if arm == "seed":
                charges = []
            elif arm == "core_budget":
                charges = pred["capped"]["charges"]
            elif arm in ("three_stage","three_stage_old_geometry"):
                charges = pred["prefix"]
            else:
                charges = [*pred["prefix"], pred["last"]]
            arms[arm] = dict(**grade(value, truth), calls=1+len(charges),
                             tokens=pred["seed_charge"]["tokens"]+sum(c["tokens"] for c in charges))
        assert all(arms["direct_reference"][k] == old[cid][k] for k in ("agent","step","joint","parsed"))
        arms["previous_terminal"] = {k: reference[cid]["arms"]["terminal_routed"][k] for k in arms["seed"]}
        independent = pred["independent"]
        assert exports["independent"][cid] == independent["parsed"]
        measured = None if independent["status"] == "unavailable_reader" else grade(exports["independent"][cid], truth)["joint"]
        data.append(dict(case=cid, phase=row["phase"], group=row["group"], arms=arms,
            restored=dict(Counter(e["relation"] for e in graph["decisions"]["full"]["restored"])),
            graph={v:dict(status=x["status"], side=x["side"], path=any(t["supporting"] for t in x["evidence"].values()),
                changed_direct=pred["arms"][v]["parsed"] != pred["arms"]["direct_reference"]["parsed"])
                for v,x in graph["decisions"].items()},
            independent=dict(status=independent["status"],joint=measured,calls=1+len(independent["charges"]),
                tokens=pred["seed_charge"]["tokens"]+sum(c["tokens"] for c in independent["charges"]),
                seed_hit=grade(exports["allowed_seed"][cid],truth)["joint"],
                challenger_hit=grade(exports["allowed_indexed"][cid],truth)["joint"]),
            previously_new_coverage=cid in previous))
    groups = {"all":data, "previous_ten_newly_covered":[r for r in data if r["previously_new_coverage"]]}
    for field, names in (("group",("Algorithm-Generated","Hand-Crafted")), ("phase",("calibration","evaluation"))):
        groups.update({v:[r for r in data if r[field]==v] for v in names})
    result = dict(passed=True,summary={k:summarize(v) for k,v in groups.items()},per_case=data,
                  audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"),predictions_sha256=audit["prediction_sha256"],
                  parser_sha256=parser_pin,previous_exposure=True,new_paid_calls=0,historical_billed_cny=None)
    s.save(out/"SCORES.json",result)
    s.save(out/"DONE.json",dict(passed=True,score_sha256=s.sha(out/"SCORES.json"),audit_sha256=result["audit_sha256"]))
    all_rows=result["summary"]["all"]
    print(json.dumps(dict(joint={k:v["joint"] for k,v in all_rows["arms"].items()},graph=all_rows["graph_mechanisms"],
                          restored=all_rows["restored_edges"], independent=all_rows["independent"])),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=s.OUT)
    main(parser.parse_args().out.resolve())
