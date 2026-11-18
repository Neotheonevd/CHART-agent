"""Freeze, fit, predict, independently replay and only then call the official Who&When scorer."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

import reviewer as rv
import fallback_trial as parent

b, policy = rv.b, rv.policy
project = b.B.PROJECT
out = project / "runs/who_cross_format184_20261118_01"
sha, load, save = b.sha, b.load, b.save
arm_names = (*rv.ARMS, "retained80", "frozen76")


def pins():
    files = [Path(__file__), Path(rv.__file__), Path(policy.__file__), Path(rv.retained.__file__),
             Path(b.policy.__file__), Path(b.nom.__file__), Path(policy.distinguishing_actions.__file__),
             Path(policy.transfer_retrieval.__file__)]
    return {p.relative_to(project).as_posix():sha(p) for p in files}


def prepare():
    rows = parent.verify()
    assert len(rows) == 184 and len({r["case"] for r in rows}) == 184
    assert load(parent.OUT/"AUDIT.json")["predictions_sha256"] == sha(parent.OUT/"PREDICTIONS.json")
    out.mkdir(parents=True, exist_ok=False)
    save(out/"PROTOCOL.json", dict(cohort=sha(b.entry.p.COHORT), baseline=sha(parent.OUT/"PREDICTIONS.json"), code=pins(),
        arms=list(arm_names), primary="full vs retained80 on 136 preassigned evaluation cases. The 48 calibration predictions are identical in all deployment variants. Report all 184 and paired wins/losses separately. The public set has been used in development.",
        design="Fit exactly once on an auxiliary calibration bank of 48 public trajectories. Decode an indexed and an original-format blind nomination per case when admitted. The component learns to recover a speaker's original action using the other view as a fallible witness; enable a bucket only with at least two net corroborations. No attribution labels during calibration or prediction. Prefix source-alignment counts were inspected during design, before freezing. No offset or case override.",
        allocation="Keep the registered parent. Within its 3-post-seed-call and 200000-post-seed-token cap try the indexed view first and original second. Learn a second-read schedule from its marginal impact on calibration decisions relative to the pooled rate. For unseen categories allow the second read. Reuse a previously charged response only on exact wire-request match. Count the separate one-time calibration bank in every experimental arm, even arms that disable some learning, and report deployment use independently.",
        competition="The challenger needs nominations from two distinct structured/numbered/original requests. For each diagnosis favoring either event, compare the two original source events using BM25 and require a distinguishing exact term. Challenger needs more supported diagnoses; ties keep the incumbent. Register every accepted change against the original speaker and byte-independent character offsets.",
        contrasts="fixed_planning always attempts the second view; strict_coordinates disables learned source grounding; direct_vote accepts raw cross-view agreement without comparing both event explanations; all_removed combines them; first_only deploys one supplementary view. Retained80 is the original untrained reference. Frozen76 is an official-scoring cross-check.",
        interpretation="These removals isolate three mechanisms of this cross-format review, not the complete historical RSI architecture. Existing responses only, zero new paid calls. Formal live same-model evaluation and the collaborator's frozen alignment remain separate.",
        inputs={v:sha(b.nom.SOURCE[v]/"PREDICTIONS_FROZEN.json") for v in policy.VIEWS}))
    save(out/"PROTOCOL_FROZEN.json", dict(sha256=sha(out/"PROTOCOL.json")))


def inputs():
    proto = load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert proto["code"] == pins() and proto["baseline"] == sha(parent.OUT/"PREDICTIONS.json")
    assert proto["cohort"] == sha(b.entry.p.COHORT) and all(proto["inputs"][v] == sha(b.nom.SOURCE[v]/"PREDICTIONS_FROZEN.json") for v in policy.VIEWS)
    rows = parent.verify()
    records = load(parent.OUT/"PREDICTIONS.json")
    assert [r["case"] for r in rows] == [r["case"] for r in records]
    return list(zip(rows, records, strict=True))


def offline():
    stack = ExitStack()
    for name in ("connect", "connect_ex"):
        stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError("Offline replay")))
    return stack


def fit(items, archive, reader):
    samples, receipts = [], []
    for row, old in items:
        if row["phase"] != "calibration":
            continue
        public, seed, fee = archive.seed(row)
        assert fee == old["seed_charge"]
        b.entry.p.shown_to_seed(row, public, archive.seeds[row["case"]])
        b.entry.native.reject_gold(public)
        b.entry.native.reject_gold(seed)
        cards = b.registry(public)
        incumbent = old["arms"]["early_repair"]["decision"]
        views, charges, notes = {}, [], []
        for view in policy.VIEWS:
            decoded, extra, note = reader.read(view, row, public, cards, charges)
            charges.extend(extra)
            notes.append(note)
            if decoded:
                views[view] = decoded
        assert len(charges) <= 2 and sum(c["tokens"] for c in charges) <= 200000
        samples.append((public["history"], incumbent, rv.seed_view(public, cards, seed), views))
        receipts.append(dict(case=row["case"], charges=charges, reads=notes))
    assert len(samples) == 48
    comp = policy.fit_components([ex[-1] for ex in samples])
    state = dict(components=comp, planning=policy.fit_planning(samples, comp))
    return state, receipts


def train():
    items = inputs()
    with offline():
        state, receipts = fit(items, b.B.Archive(), rv.ArchiveViews())
    save(out/"CALIBRATION.json", receipts)
    save(out/"STATE.json", state)
    save(out/"STATE_FROZEN.json", {n:sha(out/n) for n in ("STATE.json", "CALIBRATION.json", "PROTOCOL.json")})
    print(json.dumps(state))


def checksum(name):
    assert all(sha(out/n) == h for n, h in load(out/name).items())


def replay(audit=False):
    items = inputs()
    checksum("STATE_FROZEN.json")
    state = load(out/"STATE.json")
    records = []
    if audit:
        checksum("PREDICTIONS_FROZEN.json")
        emitted = load(out/"PREDICTIONS.json")
    else:
        (out/"STARTED").open("x").close()
    with offline(), tempfile.TemporaryDirectory(dir=out) as scratch:
        archive, reader = b.B.Archive(), rv.ArchiveViews()
        source = b.Evidence(archive)
        if audit:
            state2, charges2 = fit(items, archive, reader)
            assert state == state2 and charges2 == load(out/"CALIBRATION.json")
        for i, (row, old) in enumerate(items):
            cid = row["case"]
            public, seed, fee = archive.seed(row)
            b.entry.p.shown_to_seed(row, public, archive.seeds[cid])
            gate = b.entry.p.Gate(archive, cid, False)
            p, ext, route = rv.retained.run_case(row, public, seed, fee, Path(scratch)/cid, gate, source)
            prior = gate.charges + ext
            assert {**p, "added":ext, "route":route} == old["arms"]["early_repair"]
            assert prior == old["charges"] + old["arms"]["early_repair"]["added"] and fee == old["seed_charge"]
            incumbent = p["decision"]
            answers = {"retained80":dict(decision=incumbent), "frozen76":dict(decision=old["arms"]["frozen76"]["decision"])}
            for arm in rv.ARMS:
                if row["phase"] == "calibration":
                    a = dict(decision=incumbent, added=[], reads=[], citation=None, status="common_calibration")
                else:
                    a = rv.decide(row, public, seed, incumbent, prior, state, arm, reader)
                    if audit and arm == "full":
                        fresh = b.entry.p.Gate(archive, cid, False)
                        got, ledger = rv.run_case(row, public, seed, fee, Path(scratch)/(cid+"-full"), fresh, source, reader, state)
                        assert got == a and ledger == prior
                charges = prior + a["added"]
                assert len(charges) <= 3 and len({c["request"] for c in charges}) == len(charges)
                assert sum(c["tokens"] for c in charges) <= 200000
                if a["citation"]:
                    cite = a["citation"]
                    src = public["history"][cite["step"]]["content"][cite["start"]:cite["end"]]
                    assert b.policy.transfers.digest(src) == cite["sha256"]
                answers[arm] = a
            rec = dict(case=cid, phase=row["phase"], group=row["group"], seed_charge=fee, charges=prior, base=incumbent, arms=answers)
            if audit:
                assert rec == emitted[i]
            records.append(rec)
    if not audit:
        save(out/"PREDICTIONS.json", records)
        save(out/"PREDICTIONS_FROZEN.json", {n:sha(out/n) for n in ("PREDICTIONS.json", "STATE_FROZEN.json", "PROTOCOL.json")})
        return
    bank = [c for r in load(out/"CALIBRATION.json") for c in r["charges"]]
    usage = {}
    for arm in (*rv.ARMS, "retained80"):
        extra = [c for r in records for c in r["arms"][arm].get("added", [])]
        deployed = [c for r in records for c in [r["seed_charge"], *r["charges"]]] + extra
        use_bank = bank if arm in rv.ARMS else []
        usage[arm] = dict(deployment_calls=len(deployed), deployment_tokens=sum(c["tokens"] for c in deployed),
            additional_calls=len(extra), new_view_counts=dict(Counter(c["stage"] for c in extra)),
            total_including_calibration_calls=len(deployed+use_bank), total_including_calibration_tokens=sum(c["tokens"] for c in deployed+use_bank),
            contested=sum("rival" in r["arms"][arm] for r in records),
            switched=sum(r["base"] != r["arms"][arm]["decision"] for r in records))
    save(out/"AUDIT.json", dict(passed=True, exact_parent_ledgers=len(records), full_evaluation_entries=136, calibration_reproduced=48,
        resources=usage, calibration_calls=len(bank), calibration_tokens=sum(c["tokens"] for c in bank), physical_new_calls=0,
        new_cost_cny=0, historical_billed_cny=None, predictions_sha256=sha(out/"PREDICTIONS.json"), protocol_sha256=sha(out/"PROTOCOL.json")))


def score():
    checksum("PREDICTIONS_FROZEN.json")
    audit = load(out/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"] == sha(out/"PREDICTIONS.json")
    sys.path.insert(0, str(rv.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    records = load(out/"PREDICTIONS.json")
    rows = [r for r, _ in inputs()]
    data, _, _, scorer, summary = official.benchmark(out, rows, records, arm_names, "full", "frozen76")
    for v in load(parent.OUT/"SCORES.json")["per_case"]:
        assert all(data[v["case"]]["arms"]["retained80"][k] == v["arms"]["early_repair"][k] for k in ("actor", "step", "joint"))
    for group, s in summary.items():
        subset = [r for r in data.values() if group in ("all", r["phase"], r["group"])]
        s["vs_retained80"] = {a:official.pairs(subset, a, "retained80") for a in rv.ARMS}
    save(out/"SCORES.json", dict(passed=True, summary=summary, per_case=list(data.values()), official_scorer_sha256=scorer,
        predictions_sha256=audit["predictions_sha256"], audit_sha256=sha(out/"AUDIT.json")))
    save(out/"DONE.json", dict(passed=True, score_sha256=sha(out/"SCORES.json"), audit_sha256=sha(out/"AUDIT.json")))
    print(json.dumps({a:s["joint"] for a,s in summary["all"]["arms"].items()}))


if __name__ == "__main__":
    phases = {"prepare":prepare, "train":train, "predict":replay, "audit":lambda:replay(True), "score":score}
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=phases)
    phases[parser.parse_args().phase]()
