"""Replay the public Who&When cohort, separating the planning decision from its dispatch."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "who_observed_requirements_20261118"))
import study as previous
from selective_worktree_rules import decision_delivery as policy

entry = previous.entry
B, load, save, sha = previous.B, previous.load, previous.save, previous.sha
OUT = B.PROJECT / "runs/who_decision_delivery184_20261118_01"


def pins():
    paths = (Path(__file__), Path(policy.__file__), B.WORKTREE / "tests/test_decision_delivery.py")
    return {f.relative_to(B.PROJECT).as_posix(): sha(f) for f in paths}


def dependencies():
    names = ("PROTOCOL.json", "PROTOCOL_FROZEN.json", "PREDICTIONS.json",
             "PREDICTIONS_FROZEN.json", "AUDIT.json", "DONE.json")
    return {n: sha(previous.OUT / n) for n in names}


def prepare():
    rows = previous.verify()
    assert len(rows) == 184 and len({r["case"] for r in rows}) == 184
    assert load(previous.OUT / "AUDIT.json")["predictions_sha256"] == sha(previous.OUT / "PREDICTIONS.json")
    assert load(previous.OUT / "DONE.json")["audit_sha256"] == sha(previous.OUT / "AUDIT.json")
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "PROTOCOL.json", dict(
        n=len(rows), cohort=sha(entry.p.COHORT), code=pins(), previous=dependencies(), arms=list(policy.ARMS),
        primary="phase_aware paired against no_copy_test and the frozen owned-action parent. "
                "Official actor, step, joint, discordant IDs and two-sided exact paired p.",
        trigger="Given a supported owned browser-action nomination, compare the incumbent and challenger on the "
                "original planning record. If the same actor appears on a decision and its exact decoded dispatch, "
                "require the diagnosed action phase to support moving to that copy. The action diagnosis comes from "
                "the recorded model seed. Preserve the positive concrete scope and repeated-action paths.",
        comparators="Protect all validated copies, ignore the phase comparison, include browser attempts with no "
                    "immediate planning assessment, and preserve the native parent. Reproduce every decision of "
                    "the preceding relaxed browser condition without a feedback-text ranking.",
        exposure="Exploratory follow-up motivated by the prior 184-case paired outcomes and a verified copied "
                 "instruction. The cohort and the earlier discordant examples have been inspected. No inference "
                 "input contains an official answer, a correctness flag, a public case allowlist or a fitted cutoff.",
        controls="All 184 public cases, same seed and post-seed physical receipts, same per-case token limits "
                 "and same model responses. No new model calls. Seal all answers before scoring. Re-run each "
                 "primary decision separately and source-check the actual text, attribution and ledger."))
    save(OUT / "PROTOCOL_FROZEN.json", {"sha256": sha(OUT / "PROTOCOL.json")})


def verify():
    doc = load(OUT / "PROTOCOL.json")
    assert load(OUT / "PROTOCOL_FROZEN.json")["sha256"] == sha(OUT / "PROTOCOL.json")
    assert doc["code"] == pins() and doc["previous"] == dependencies()
    assert doc["cohort"] == sha(entry.p.COHORT)
    return previous.verify()


def decide(case, public, seed, current, arms):
    entry.native.reject_gold(public)
    entry.native.reject_gold(seed)
    history = public["history"]
    offers = {}
    registered = {}
    result = {}
    for arm in arms:
        extra = arm == "all_observed_attempts"
        if arm != "parent" and extra not in offers:
            offers[extra] = policy.propose(history, public["question"], seed, current, extra)
        choice, proof = policy.choose(history, seed, current, offers.get(extra), arm)
        answer, status, citation = current, "parent", None
        if choice:
            proposed = {k: choice[k] for k in ("agent", "step")}
            if proposed != current:
                key = entry.native.digest(choice)
                if key not in registered:
                    registered[key] = entry.register(case, public, seed, choice)
                target, status, citation = registered[key]
                answer = target or current
        result[arm] = dict(decision=answer, status=status, citation=citation, copy_proof=proof)
    return result


def run_case(case, public, seed, folder, transport, arm="phase_aware"):
    base = entry.parent.run_case(case, public, seed, folder, transport)
    return decide(case, public, seed, base["decision"], [arm])[arm]


def check_sources(public, responses):
    history = public["history"]
    for response in responses.values():
        ref = response["citation"]
        if ref:
            text = history[ref["step"]]["content"]
            assert policy.transfer.digest(text[ref["start"]:ref["end"]]) == ref["sha256"]
        proof = response["copy_proof"]
        if proof:
            event = history[proof["source"]]
            planned = json.loads(event["content"][len(policy.transfer.LEDGER):])
            text = planned["instruction_or_question"]["answer"].strip()
            dest = planned["next_speaker"]["answer"]
            sent = history[proof["delivery"]]
            assert policy.transfer.speaker(sent) == f"Orchestrator (-> {dest})"
            assert sent["content"].strip() == text
            assert policy.transfer.digest(text) == proof["payload_sha256"]


def run(audit):
    rows = verify()
    reference = load(previous.OUT / "PREDICTIONS.json")
    if audit:
        assert all(sha(OUT / name) == h for name, h in load(OUT / "PREDICTIONS_FROZEN.json").items())
        frozen = load(OUT / "PREDICTIONS.json")
    else:
        (OUT / "STARTED").open("x").close()
    records = []
    with ExitStack() as guards, tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for key in ("connect", "connect_ex"):
            guards.enter_context(patch.object(socket.socket, key, side_effect=AssertionError("Offline replay")))
        archive = B.Archive()
        for i, (row, old) in enumerate(zip(rows, reference, strict=True)):
            case = row["case"]
            assert case == old["case"]
            public, seed, seed_charge = archive.seed(row)
            entry.p.shown_to_seed(row, public, archive.seeds[case])
            gate = entry.p.Gate(archive, case, False)
            base = entry.parent.run_case(case, public, seed, Path(scratch) / case, gate)["decision"]
            assert (seed_charge, gate.charges, base) == (old["seed_charge"], old["charges"], old["base"])
            arms = decide(case, public, seed, base, policy.ARMS)
            relaxed = old["arms"]["without_browser_feedback"]
            assert all(arms["no_copy_test"][k] == relaxed[k] for k in ("decision", "status", "citation")), case
            record = dict(case=case, phase=row["phase"], group=row["group"], base=base, arms=arms,
                          seed_charge=seed_charge, charges=gate.charges)
            if audit:
                independent = entry.p.Gate(archive, case, False)
                answer = run_case(case, public, seed, Path(scratch) / (case+"-single"), independent)
                assert answer == arms["phase_aware"] and independent.charges == gate.charges
                assert record == frozen[i], case
                check_sources(public, arms)
            records.append(record)
    if audit:
        stats = {}
        for arm in policy.ARMS:
            proofs = [r["arms"][arm]["copy_proof"] for r in records if r["arms"][arm]["copy_proof"]]
            stats[arm] = dict(same_instruction=len(proofs), vetoed=sum(p["veto"] for p in proofs),
                              diagnosed=dict(Counter(p["diagnosed_phase"] or "unknown" for p in proofs)))
        summary = dict(passed=True, cases=len(records), exact_previous_relaxed=184, exact_parent_ledgers=184,
                       independent_single_entries=184, copy_evidence=stats,
                       logical_calls=sum(1+len(r["charges"]) for r in records),
                       logical_tokens=sum(r["seed_charge"]["tokens"]+sum(x["tokens"] for x in r["charges"]) for r in records),
                       physical_new_calls=0, new_cost_cny=0, historical_billed_cny=None,
                       predictions_sha256=sha(OUT / "PREDICTIONS.json"), protocol_sha256=sha(OUT / "PROTOCOL.json"))
        save(OUT / "AUDIT.json", summary)
        print(json.dumps(summary))
    else:
        save(OUT / "PREDICTIONS.json", records)
        save(OUT / "PREDICTIONS_FROZEN.json", {k: sha(OUT / k) for k in ("PROTOCOL.json", "PREDICTIONS.json")})
        print(f"Sealed {len(records)} predictions for each of {len(policy.ARMS)} arms")


def score():
    # The official reader is first imported here, after independent replay and integrity checks.
    rows = verify()
    assert all(sha(OUT / n) == h for n, h in load(OUT / "PREDICTIONS_FROZEN.json").items())
    audit = load(OUT / "AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"] == sha(OUT / "PREDICTIONS.json")
    assert audit["independent_single_entries"] == audit["exact_parent_ledgers"] == len(rows)
    sys.path.insert(0, str(HERE.parent / "who_observed_requirements_20261118"))
    import score as official
    data, _, _, scorer, summary = official.benchmark(OUT, rows, load(OUT / "PREDICTIONS.json"),
                                                     policy.ARMS, "phase_aware", "parent")
    prior = load(previous.OUT / "SCORES.json")["per_case"]
    for r in prior:
        assert data[r["case"]]["arms"]["no_copy_test"] == r["arms"]["without_browser_feedback"]
    save(OUT / "SCORES.json", dict(passed=True, summary=summary, per_case=list(data.values()),
         official_scorer_sha256=scorer, predictions_sha256=audit["predictions_sha256"], audit_sha256=sha(OUT / "AUDIT.json")))
    save(OUT / "DONE.json", dict(passed=True, score_sha256=sha(OUT / "SCORES.json"), audit_sha256=sha(OUT / "AUDIT.json")))
    print(json.dumps(summary["all"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("prepare", "predict", "audit", "score"))
    stage = cli.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "score":
        score()
    else:
        run(stage == "audit")
