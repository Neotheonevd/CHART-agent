"""Preflight, run and replay fixed-location TRAIL category checks on archived O/P prefixes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import category_read
import fresh_full as archive
import recover_fresh as recovery
from fresh_full import base, io, p

HERE = Path(__file__).resolve().parent
OUT = base.OUT / "category_read_20261123"
ARMS = ("closed", "open")
OUTPUT_CAP = 4096


def body(instruction, payload):
    return dict(model="deepseek-flash", temperature=0.0, max_tokens=OUTPUT_CAP, thinking={"type": "disabled"},
                response_format={"type": "json_object"}, messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": io.canonical(payload).decode()},
                ])


def code():
    return {item.name: io.sha(item) for item in (
        Path(__file__), HERE / "category_read.py", HERE / "fresh_full.py", HERE / "policy.py", Path(io.__file__),
    )}


def cohort():
    return [case for case, value in sorted(io.read(base.OUT / "INPUTS.json")["sample"].items())
            if value["phase"] == "evaluation"]


def task(api, cohort_case, draw, tax, recovery_seal):
    original = recovery.DEFAULT / "replay" / draw / "cases" / f"{cohort_case}.json"
    assert io.sha(original) == recovery_seal["cases"][f"{draw}/{cohort_case}"]
    case = io.read(original)
    floor, proposals = case["outputs"]["floor"], case["proposals"]
    selected = [pair for pair in proposals if pair not in floor][:p.MAX_EDITS]
    assert p.unverified(floor, proposals) == case["outputs"]["blind3"]
    prefix = case["prefix"]
    discover = case["tail"].get("discover", {})
    spent = sum(v["tokens"] + v["liability"] for v in prefix) + discover.get("debit", 0)
    remaining = base.old.CAP - spent
    report = dict(archive=io.sha(original), remaining=remaining, selected=len(selected),
                  new_calls={}, prior_slots=len(prefix) + int(bool(discover)))
    if not case["eligible"] or discover.get("status") != "complete" or not selected:
        report["status"] = "no_complete_prefix" if not case["eligible"] else (
            "no_complete_discovery" if discover.get("status") != "complete" else "no_nomination"
        )
        return report, case, {}, []
    assert report["prior_slots"] == 6
    trace = base.target_inputs.trace_for("trail", cohort_case)
    positions = {row["identifier"]: i for i, row in enumerate(trace.events)}
    sources = base.source.exposure(trace)
    view = dict(sources=sources, categories=tax["categories"], definitions=tax["definitions"])
    assert discover["request"] == io.key(body(p.DISCOVERY, view))
    offered = p.make_pool(floor, selected, [], positions, tax["categories"], f"{cohort_case}{draw}")
    assert len(offered) == len(selected)
    packet = dict(view, draft=p.public_pairs({f"D{i}": pair for i, pair in enumerate(floor)}, positions),
                  offers=p.public_pairs(offered, positions))
    requests = {arm: body(category_read.PROMPT + category_read.ALLOWANCE[arm], packet) for arm in ARMS}
    assert requests["closed"]["messages"][1] == requests["open"]["messages"][1]
    report["new_calls"] = {arm: dict(request=io.key(req), reserve=api.s.reserve(req)) for arm, req in requests.items()}
    assert all(api.p.digest(api.p.encoded(req)) == report["new_calls"][arm]["request"]
               for arm, req in requests.items())
    report["status"] = "ready" if all(v["reserve"] <= remaining for v in report["new_calls"].values()) else "cap"
    return report, case, requests, (offered, selected, trace, positions, sources)


def freeze(dest):
    case_ids = cohort()
    assert len(case_ids) == 77 and len(case_ids) == len(set(case_ids))
    path = recovery.DEFAULT / "RECOVERY_SEAL.json"
    recovery_seal = io.read(path)
    api = io.enable_wire(False)
    _, _, tax = base.target_inputs.trail_context()
    with archive.sealed_labels(api, False):
        cases = {d: {c: task(api, c, d, tax, recovery_seal)[0] for c in case_ids} for d in archive.DRAWS}
    reserve = [v["reserve"] - OUTPUT_CAP for draw in cases.values() for row in draw.values()
               if row["status"] == "ready" for v in row["new_calls"].values()]
    # Decimal peak rate upper bound, assuming all input cache misses and maximum output.
    micro_usd = (3*sum(reserve) + 12*OUTPUT_CAP*len(reserve) + 9) // 10
    registration = dict(model="deepseek-flash", output_cap=OUTPUT_CAP, explicit_new_calls=len(reserve),
                        worst_case_input_tokens=sum(reserve), max_new_output_tokens=len(reserve)*OUTPUT_CAP,
                        peak_bound_micro_usd=micro_usd, cohort_size=len(case_ids), code=code(),
                        parent_sha256=io.sha(path), cases=cases)
    digest = io.save(dest / "REGISTRATION.json", registration)
    totals = {d: dict(Counter(r["status"] for r in values.values())) for d, values in cases.items()}
    print("Preflight", digest, totals, "max calls", len(reserve), "peak USD", micro_usd / 1_000_000, flush=True)


@contextmanager
def dispatch_lock(dest, live):
    if not live:
        yield
        return
    lock = dest / "DISPATCH.lock"
    with lock.open("x"):
        pass
    try:
        yield
    finally:
        lock.unlink()


def evaluate_task(api, c, d, tax, parent, expected, dest, live):
    report, original, requests, context = task(api, c, d, tax, parent)
    assert report == expected
    first = original["outputs"]["blind3"]
    values = {name: first for name in ("open", "closed", "no_exclusion", "no_binding", "no_drop")}
    values.update({name: original["outputs"][name] for name in ("peer", "blind3", "challenge")})
    job = dict(status=report["status"], meters={}, audit={}, outputs=values, edits={})
    if report["status"] != "ready":
        return job
    offered, selected, trace, positions, sources = context
    order = ARMS if int(io.key([c, d, "category_read_order"])[:2], 16) % 2 == 0 else ARMS[::-1]
    for arm in order:
        box = dest / "wire" / d / c / arm
        attempted = (box / "slot_00").exists()
        mode = "live" if live and not attempted else "replay"
        raw, meter = api.dispatch(mode, box, requests[arm], report["remaining"])
        assert (meter["request"], meter["reserve"]) == tuple(report["new_calls"][arm][k]
                                                              for k in ("request", "reserve"))
        assert meter["debit"] <= meter["reserve"] <= report["remaining"]
        job["meters"][arm] = meter
        def bind(event, quote):
            return base.source.locate(dict(event=event, quote=quote), trace, sources)
        checks = category_read.assess(api.completion(raw), offered, positions, tax["categories"], bind, p.distinct)
        job["audit"][arm] = dict(offers=offered, checks=checks)
        for gate in category_read.MODES if arm == "open" else ("primary",):
            key = arm if gate == "primary" else gate
            outputs, applied = category_read.apply(original["outputs"]["floor"], selected, offered, checks, arm, gate)
            values[key] = outputs
            job["edits"][key] = applied
    return job


def run(dest, live, workers, usd_cap):
    registration = io.read(dest / "REGISTRATION.json")
    assert registration["code"] == code()
    if live:
        commitment = io.read(dest / "REMOTE_REGISTRATION.json")
        assert commitment["sha256"] == io.sha(dest / "REGISTRATION.json")
        assert len(commitment["commit"]) == 40
        assert usd_cap is not None and registration["peak_bound_micro_usd"] <= usd_cap*1_000_000
    path = recovery.DEFAULT / "RECOVERY_SEAL.json"
    assert registration["parent_sha256"] == io.sha(path)
    parent = io.read(path)
    work = registration["cases"]
    assert all(set(v) == set(cohort()) for v in work.values())
    api = io.enable_wire(live)
    _, _, tax = base.target_inputs.trail_context()
    def review(job):
        d, c, expected = job
        result = evaluate_task(api, c, d, tax, parent, expected, dest, live)
        name = dest / ("live" if live else "replay") / d / f"{c}.json"
        if not live:
            assert io.key(result) == io.sha(dest / "live" / d / f"{c}.json")
        io.save(name, result)
        return d, c, result

    tasks = [(d, c, expected) for c in cohort() for d in archive.DRAWS for expected in (work[d][c],)]
    guard = nullcontext() if live else patch.object(socket.socket, "connect_ex", side_effect=recovery.Mismatch())
    if not live:
        sys.addaudithook(recovery.no_network)
    results = {d: {} for d in archive.DRAWS}
    with dispatch_lock(dest, live), guard, archive.sealed_labels(api, live), ThreadPoolExecutor(workers) as pool:
        for i, (d, c, result) in enumerate(pool.map(review, tasks), 1):
            results[d][c] = result
            if i % 20 == 0 or i == len(tasks):
                print("Live" if live else "Replayed", i, "/", len(tasks), flush=True)
    if not live:
        seal(dest, results, parent, registration)


def seal(dest, results, parent, registration):
    ids = set()
    for name, row in parent["physical_journals"].items():
        if row["status"].upper() == "COMPLETE":
            prior, = io.read(archive.OUT / name)["receipts"]
            ids.add(io.hash_bytes(prior["response_id"].encode()))
    calls = Counter()
    tokens = Counter()
    observed, approved = set(), set()
    outcomes = {}
    for d, cases in results.items():
        outcomes[d] = {}
        for c, job in cases.items():
            outcome = dict(outputs=job["outputs"], edits=job["edits"], status=job["status"], meters=job["meters"])
            outcomes[d][c] = outcome
            for arm, meter in job["meters"].items():
                box = dest / "wire" / d / c / arm / "slot_00"
                journal, = box.glob("attempt_*/api.json")
                approved.add(journal.resolve())
                receipt, = io.read(journal)["receipts"]
                assert receipt["request_hash"] == meter["request"] and receipt["reserved_tokens"] == meter["reserve"]
                assert not receipt["dry_run"] and not receipt["automatic_retry"]
                calls[meter["status"]] += 1
                if meter["status"] == "complete":
                    response = journal.parent / receipt["wire_response_file"]
                    assert io.sha(response) == receipt["response_sha256"] == meter["response"]
                    raw = io.read(response)
                    identity = io.hash_bytes(raw["id"].encode())
                    assert identity == meter["id_hash"] and identity not in ids and identity not in observed
                    assert raw["id"] == receipt["response_id"] and raw["model"] == "deepseek-flash"
                    assert raw["usage"]["total_tokens"] == meter["debit"] and receipt["http_status"] == 200
                    observed.add(identity)
                    tokens.update({k: raw["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                               "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")})
                else:
                    assert meter["status"] == "unknown" and receipt["status"] in ("UNKNOWN", "IN_FLIGHT")
                    tokens["unresolved_reserved_tokens"] += meter["reserve"]
    assert {p.resolve() for p in (dest / "wire").glob("*/*/*/slot_00/attempt_*/api.json")} == approved
    assert sum(calls.values()) == registration["explicit_new_calls"]
    frozen = dict(registration_sha256=io.sha(dest / "REGISTRATION.json"), calls=dict(calls), usage=dict(tokens),
                  case_results=outcomes)
    print("Sealed category results", io.save(dest / "SEALED.json", frozen), dict(calls), dict(tokens), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "live", "replay"))
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--usd-cap", type=float)
    args = parser.parse_args()
    dest = args.dest.resolve()
    if args.action == "freeze":
        freeze(dest)
    else:
        run(dest, args.action == "live", args.workers, args.usd_cap)
