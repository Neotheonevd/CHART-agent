"""Fit review experience without attribution labels and seal decisions before official scoring."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

import retained_entry as e
from archive_exchange import Sources
import fallback_trial as predecessor

b, io = e.b, e.io
sha, load, save = b.sha, b.load, b.save
ROOT = b.B.PROJECT
OUT = ROOT / "runs/who_dynamic_wire184_20261118_02"
ARMS = ("learned", "without_planner_experience", "without_component_experience",
        "without_explanation_contrast", "retained80", "fixed_separate")
CHECK = ("decision", "citation", "status", "route")


@contextmanager
def offline():
    def denied(*args, **kwargs):
        raise AssertionError("Network is disabled for the archive study")
    with ExitStack() as guards:
        for key in ("connect", "connect_ex"):
            guards.enter_context(patch.object(socket.socket, key, denied))
        yield


def pins():
    paths = [Path(mod.__file__) for mod in (e, e.experience, e.io, e.durable)]
    paths += [*Path(__file__).parent.glob("*.py"), e.io.TEMPLATE]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def prepare():
    rows = predecessor.verify()
    historic = load(predecessor.OUT / "AUDIT.json")
    assert historic["passed"] and historic["predictions_sha256"] == sha(predecessor.OUT / "PREDICTIONS.json")
    assert sum(r["phase"] == "calibration" for r in rows) == 48 and len(rows) == 184
    OUT.mkdir(parents=True, exist_ok=False)
    protocol = dict(code=pins(), cohort=sha(b.entry.p.COHORT), prior=historic["predictions_sha256"],
        prior_audit=sha(predecessor.OUT / "AUDIT.json"), arms=list(ARMS), n=184,
        model="deepseek-flash", calls="one initial diagnosis, at most three reviews and 200000 post-seed reserved/used tokens per case",
        inference="Construct every request from public task, reference task answer, history and replies actually returned on the current path. "
                  "Lookup by full serialized provider body. No case-indexed model answer is a policy input.",
        calibration="Two forced final reviewers plus a separately requested indexed diagnosis on the 48 public calibration cases. "
                    "The indexed speaker and step must register and its rationale must share a textual witness with the step. "
                    "One vote per mechanism per case. Train by evidence class (terminal, edge, unverified). "
                    "Switch the review contract or veto a proposed switch at a two-vote net margin. No benchmark correctness.",
        deployment="Freeze both memory tables before the 136-case suffix. Four learned intervention arms use the identical retained-policy warm-up "
                   "on the first 48. fixed_separate removes contrast on all 184. A score on this previously explored public split is developmental.",
        pricing="Archived physical token usage is shown. No remote calls. Do not impute a bill.",
        controls="Exact replay of the sealed 80/184 policy including ordered receipts. Audit genuine HTTP serialization through a local byte fixture. "
                 "Intervene on seed, candidate and Reader return before the next generated request, without scoring the synthetic returns.")
    save(OUT / "PROTOCOL.json", protocol)
    save(OUT / "PROTOCOL_FROZEN.json", dict(sha256=sha(OUT / "PROTOCOL.json")))


def verify():
    p = load(OUT / "PROTOCOL.json")
    assert load(OUT / "PROTOCOL_FROZEN.json")["sha256"] == sha(OUT / "PROTOCOL.json")
    assert p["code"] == pins() and p["cohort"] == sha(b.entry.p.COHORT)
    assert p["prior"] == sha(predecessor.OUT / "PREDICTIONS.json") and p["prior_audit"] == sha(predecessor.OUT / "AUDIT.json")
    return predecessor.verify()


def public_case(row):
    path = b.B.FACTS / "cases" / row["case"] / "PUBLIC.json"
    assert sha(path) == row["public_sha256"]
    return load(path)


def one(row, public, folder, exchange, **opts):
    return e.run_case(row["case"], row["group"], row["filename"], public, folder, exchange, **opts)


def bank(row, public, folder, source):
    heads = {head: one(row, public, folder / head, source, forced=head) for head in ("facts", "direct")}
    req = io.Request.build("indexed", io.public_messages(public,row["group"],"indexed"))
    raw = source.body(req)
    wire = json.loads(raw)
    content = wire["choices"][0]["message"]["content"].strip()
    cards = b.registry(public)
    nomination = b.policy.independent_nomination.register(io.parse_plain(content,row["filename"]), cards)
    anchor = None
    if nomination:
        reason = b.policy.independent_nomination.rationale(content)
        anchor = b.policy.offer(public["history"], cards, nomination["step"], reason, "blind_indexed")
    attestation = ({k: anchor[k] for k in ("step","agent","source_sha256","action")} if anchor else None)
    traces = [x["review"] for x in heads.values()]
    ready = all(x and "registered" in x for x in traces)
    if ready:
        assert all(traces[0][k] == traces[1][k] for k in ("context","incumbent","candidate"))
    example = dict(case=row["case"], context=traces[0]["context"] if ready else None,
                   incumbent=traces[0]["incumbent"] if ready else None, candidate=traces[0]["candidate"] if ready else None,
                   head_decisions={k:h["review"]["registered"] if ready else None for k,h in heads.items()},
                   witness=nomination if anchor else None, attestation=attestation)
    charges = {k:[h["seed_charge"], *h["charges"]] for k,h in heads.items()}
    charges["independent_indexed"] = [dict(request=req.key, response=hashlib.sha256(raw).hexdigest(),
        tokens=wire["usage"]["total_tokens"], reserve=req.reserve)]
    return example, charges


def calibration(rows, folder, source):
    examples, ledgers = [], {}
    for row in rows:
        if row["phase"] == "calibration":
            example, fees = bank(row, public_case(row), folder / row["case"], source)
            examples.append(example)
            ledgers[row["case"]] = fees
    assert len(examples) == 48
    return dict(examples=examples, charges=ledgers, state=e.experience.fit(examples))


def settings(arm, phase, state):
    if arm == "fixed_separate":
        return dict(competition=False)
    if phase == "calibration" or arm == "retained80":
        return {}
    return dict(state=state,routing=arm!="without_planner_experience",admission=arm!="without_component_experience",
                competition=arm!="without_explanation_contrast")


def expect_parent(new, old):
    prev = old["arms"]["early_repair"]
    assert all(new[k] == prev[k] for k in CHECK)
    assert new["seed_charge"] == old["seed_charge"] and new["native_charges"] == old["charges"]
    assert new["additional"] == prev["added"] and new["charges"] == old["charges"] + prev["added"]


def predict():
    rows = verify()
    with offline(), tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        source = Sources()
        cal = calibration(rows, folder / "bank", source)
        save(OUT / "CALIBRATION.json", cal)
        save(OUT / "STATE_FROZEN.json",dict(calibration_sha256=sha(OUT / "CALIBRATION.json"),
                                            state_sha256=e.core.digest(cal["state"])))
        records = []
        for row in rows:
            public = public_case(row)
            conditions, answers = {}, {}
            for arm in ARMS:
                opts = settings(arm,row["phase"],cal["state"])
                key = e.core.digest(opts)
                if key not in conditions:
                    conditions[key] = one(row,public,folder/row["case"]/arm,source,**opts)
                answers[arm] = conditions[key]
            records.append(dict(case=row["case"],group=row["group"],phase=row["phase"],arms=answers,
                                base=answers["retained80"]["decision"]))
        save(OUT / "PREDICTIONS.json", records)
        files=("PREDICTIONS.json","PROTOCOL.json","CALIBRATION.json","STATE_FROZEN.json")
        save(OUT / "PREDICTIONS_FROZEN.json",{k:sha(OUT/k) for k in files})


def frozen():
    assert all(sha(OUT / n) == h for n,h in load(OUT/"PREDICTIONS_FROZEN.json").items())
    return load(OUT/"PREDICTIONS.json")


def grade():
    rows, records = verify(), frozen()
    audit = load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"] == sha(OUT/"PREDICTIONS.json")
    for r,old in zip(records,load(predecessor.OUT/"PREDICTIONS.json"),strict=True):
        assert r["case"] == old["case"]
        r["arms"]["frozen76"] = dict(decision=old["arms"]["frozen76"]["decision"])
    sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    import score as official
    data,_,_,scorer,summary = official.benchmark(OUT,rows,records,(*ARMS,"frozen76"),"learned","frozen76")
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
         predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print({k:v["joint"] for k,v in summary["all"]["arms"].items()})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("phase",choices=("prepare","predict","audit","score"))
    phase = cmd.parse_args().phase
    if phase == "audit":
        import wire_audit
        wire_audit.main()
    else:
        {"prepare":prepare,"predict":predict,"score":grade}[phase]()
