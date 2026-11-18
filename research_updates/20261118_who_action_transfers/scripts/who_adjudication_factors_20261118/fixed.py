"""Seal the eight interventions, reopen the physical replies, and score eligibility and selection separately."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

import contracts as rules

ids, a, s = rules.ids, rules.allocator, rules.wire_study
sys.path.insert(0, str(rules.HERE.parent / "who_clean_factorial_20261118"))
import core_trial as previous

load, save, sha = s.load, s.save, s.sha
OUT = s.ROOT / "runs/who_adjudication_factors184_20261118_01"
REF = s.ROOT / "runs/who_native_clean_factorial184_20261118_01"
wire = a.parent.parent.wire_audit


def code():
    paths = [Path(__file__), Path(rules.__file__), rules.HERE / "test_contracts.py",
             Path(rules.engine.__file__), Path(a.__file__), Path(previous.__file__)]
    return {path.resolve().relative_to(s.ROOT).as_posix(): sha(path) for path in paths}


def dependencies():
    return {k: sha(Path(v.__file__)) for k, v in (("state_flow", rules.flow), ("direct_choice", rules.engine.native))}


def prepare():
    rows, _ = ids.verify()
    assert len(rows) == 184 and load(REF / "DONE.json")["score_sha256"] == sha(REF / "SCORES.json")
    OUT.mkdir(exist_ok=False)
    save(OUT / "PROTOCOL.json", dict(
        n=184, code=code(), upstream=dependencies(), previous_predictions=sha(REF / "PREDICTIONS.json"),
        identities=sha(ids.OUT / "FAMILIES.json"), arms=[c.__dict__ | {"arm": c.name} for c in rules.CONTRACTS],
        design="The previous 80 to 75 result bundled three changes. Independently change the facts model instructions and alternative hypothesis, terminal direct reviewer routing, and deterministic requirement of a bypassed-input Reader relation for switching. Keep ordinary evidence registration and every other decision rule unchanged. A direct-eligible terminal case uses the original direct contract regardless of the unused facts instruction setting. With the restriction enabled, apply the same relation veto to any direct switch.",
        sampling="All 184 previously studied public trajectories; calibration 48 unchanged under the default implementation, eight prospectively specified interventions on the original 136 subsequent cases. No model-fitted labels, case lists or evaluation correctness guide the policy. Public examples are development observations.",
        resources="Historical deepseek-flash responses matched by serialized request body, one initial and at most three subsequent requests with 200000 post-seed tokens. Distinct prompts require their own original responses. Seal unsupported requests, if any, without imputation.",
        verification="Rebuild both historical composite endpoints, including each charged receipt. Independently instantiate the same program from raw provider bytes with network and filesystem guards. Compare paired decisions with official scoring, candidate availability before the verdict and success conditional on a correct alternative."))
    save(OUT / "PROTOCOL_FROZEN.json", {"sha256": sha(OUT / "PROTOCOL.json")})


def verify():
    rows, _ = ids.verify()
    p = load(OUT / "PROTOCOL.json")
    assert p["code"] == code() and p["upstream"] == dependencies()
    assert p["previous_predictions"] == sha(REF / "PREDICTIONS.json") and p["identities"] == sha(ids.OUT / "FAMILIES.json")
    assert sha(OUT / "PROTOCOL.json") == load(OUT / "PROTOCOL_FROZEN.json")["sha256"]
    return rows


def execute(audit):
    rows = verify()
    publics = {r["case"]: s.public_case(r) for r in rows}
    old = load(REF / "PREDICTIONS.json")
    if audit:
        assert all(sha(OUT / k) == v for k, v in load(OUT / "PREDICTIONS_FROZEN.json").items())
    results = []
    with s.offline(), tempfile.TemporaryDirectory(dir=rules.HERE) as tmp:
        archive = a.parent.parent.ProposalSources()
        backend = wire.PhysicalBytes(archive) if audit else archive
        with (wire.file_boundary() if audit else nullcontext()):
            for row, base in zip(rows, old, strict=True):
                assert row["case"] == base["case"]
                arms, ledger = {}, {}
                for selected in rules.CONTRACTS:
                    c = rules.DEFAULT if row["phase"] == "calibration" else selected
                    record = previous.Recording(backend)
                    try:
                        result = rules.run_fixed(row, publics[row["case"]], Path(tmp)/row["case"]/selected.name, record, c)
                    except previous.MissingRequest:
                        cell = dict(pending=record.pending)
                    else:
                        charges = result.pop("charges")
                        assert record.accepted == charges
                        cell = result
                    cell["fees"] = [f["request"] for f in record.accepted]
                    assert 1 <= len(record.accepted) <= 4 and sum(f["tokens"] for f in record.accepted[1:]) <= rules.engine.io.POST_TOKENS
                    for fee in record.accepted:
                        assert ledger.setdefault(fee["request"], fee) == fee
                    arms[selected.name] = cell
                for selected, prior in ((rules.DEFAULT,"c1_p1_m1"),(rules.LEGACY_SEPARATE,"c0_p1_m1")):
                    cell = arms[selected.name]
                    assert cell["decision"] == base["arms"][prior]["decision"] and cell["fees"] == base["arms"][prior]["fees"]
                    assert all(ledger[k] == base["receipts"][k] for k in cell["fees"])
                results.append(dict(case=row["case"], group=row["group"], phase=row["phase"],
                                    base=arms[rules.DEFAULT.name]["decision"], arms=arms, receipts=ledger))
    if not audit:
        save(OUT / "PREDICTIONS.json", results)
        save(OUT / "PREDICTIONS_FROZEN.json", {k: sha(OUT / k) for k in ("PREDICTIONS.json", "PROTOCOL.json")})
        return
    assert results == load(OUT / "PREDICTIONS.json")
    costs = {}
    for name in results[0]["arms"]:
        fees = [r["receipts"][k] for r in results for k in r["arms"][name]["fees"]]
        costs[name] = dict(calls=len(fees), tokens=sum(f["tokens"] for f in fees),
                           missing=sum("pending" in r["arms"][name] for r in results))
    for c in rules.CONTRACTS:
        opposite = rules.Contract(c.compare, c.route_direct, not c.bypass_only)
        assert all(r["arms"][c.name]["fees"] == r["arms"][opposite.name]["fees"] for r in results)
    save(OUT / "AUDIT.json", dict(passed=True, exact_parent_ledgers=184, matched_historical_endpoints=2,
         costs=costs, new_remote_calls=0, new_cost_cny=0, protocol_sha256=sha(OUT/"PROTOCOL.json"),
         predictions_sha256=sha(OUT/"PREDICTIONS.json")))


def official_parser():
    sys.path.insert(0, str(rules.HERE.parent / "who_observed_requirements_20261118"))
    import score
    return score


def selections(rows, records, scorer, gold, name):
    """Score the model's raw coordinates with the same official parser as the submitted decision."""
    grade = official_parser()
    diagnostic = {r["case"]:r["arms"][name].get("diagnosis", {}) for r in records}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        parsed = {k: grade.exported(scorer, Path(tmp), k, rows, {case: obj.get(k) for case, obj in diagnostic.items()})
                  for k in ("seed", "alternative", "native")}
    def correct(k, case):
        obj = parsed[k].get(case, {})
        return (obj.get("predicted_agent"), obj.get("predicted_step")) == tuple(gold[case])
    counts = Counter()
    details = []
    for row, record in zip(rows, records, strict=True):
        if row["phase"] != "evaluation" or "pending" in record["arms"][name]:
            continue
        case = row["case"]
        d = diagnostic[case]
        counts["evaluation_cases"] += 1
        if d.get("alternative"):
            counts["distinct_candidate_proposed"] += 1
        if correct("alternative", case):
            counts["alternative_correct"] += 1
            counts["alternative_correct_seed_wrong"] += not correct("seed", case)
            counts["correct_alternative_reached_judge"] += "head" in d
            counts["correct_alternative_selected_natively"] += correct("native", case)
            details.append(dict(case=case, arrived="head" in d, head=d.get("head"), signal=d.get("model_signal"),
                                open_status=d.get("open_status"), status=d.get("effective_status"),
                                selected=correct("native", case)))
    return dict(counts=dict(counts), cases=details)


def grade():
    rows = verify()
    data = load(OUT / "PREDICTIONS.json")
    audit = load(OUT / "AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"] == sha(OUT / "PREDICTIONS.json")
    complete = [name for name, value in audit["costs"].items() if value["missing"] == 0]
    for record, old in zip(data, load(s.predecessor.OUT / "PREDICTIONS.json"), strict=True):
        assert record["case"] == old["case"]
        record["arms"]["frozen76"] = dict(decision=old["arms"]["frozen76"]["decision"])
    grade_mod = official_parser()
    scored, gold, scorer, pin, summary = grade_mod.benchmark(OUT, rows, data, (*complete, "frozen76"), rules.DEFAULT.name, "frozen76")
    isolated = {}
    for c in rules.CONTRACTS:
        neighbors = {"facts_instruction":rules.Contract(not c.compare,c.route_direct,c.bypass_only),
                     "terminal_reviewer":rules.Contract(c.compare,not c.route_direct,c.bypass_only),
                     "relation_gate":rules.Contract(c.compare,c.route_direct,not c.bypass_only)}
        isolated[c.name] = {key:grade_mod.pairs(list(scored.values()),c.name,other.name)
                            for key,other in neighbors.items() if c.name in complete and other.name in complete}
    opportunities = {name:selections(rows,data,scorer,gold,name) for name in complete}
    save(OUT / "MECHANISMS.json", dict(paired=isolated, candidate_selection=opportunities,
                                        predictions_sha256=audit["predictions_sha256"]))
    save(OUT / "SCORES.json", dict(passed=True, summary=summary, per_case=list(scored.values()),
         mechanisms_sha256=sha(OUT/"MECHANISMS.json"), official_scorer_sha256=pin,
         audit_sha256=sha(OUT/"AUDIT.json"), predictions_sha256=audit["predictions_sha256"]))
    save(OUT / "DONE.json", dict(passed=True, score_sha256=sha(OUT/"SCORES.json"), audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "audit", "score"))
    stage = parser.parse_args().stage
    if stage in ("predict", "audit"):
        execute(stage == "audit")
    else:
        {"prepare":prepare, "score":grade}[stage]()
