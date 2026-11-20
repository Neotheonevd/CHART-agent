"""Freeze both graph comparisons, replay the old physical receipts, and locate missing new Readers."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch

import archive as h

OUT, B, N, native = h.OUT, h.B, h.N, h.native
load, save, sha = h.load, h.save, h.sha
VARIANTS = {"full": {}, "without_within": {"within": False}, "without_nested": {"nested": False},
            "without_local_competition": {"compete": False}, "old_geometry": {"within": False, "nested": False}}
ARMS = (*VARIANTS, "direct_reference", "three_stage", "three_stage_old_geometry", "core_budget", "seed")


def code_pins():
    paths = [*h.HERE.glob("*.py"), Path(h.rule.__file__), Path(h.pair_read.__file__),
             B.WORKTREE/"tests/test_responsibility_graph.py"]
    return {p.relative_to(B.PROJECT).as_posix(): sha(p) for p in paths}


def prepare(out):
    assert out.is_relative_to(B.PROJECT/"runs")
    rows = N.verify(N.OUT)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"PUBLIC_COHORT.json", rows)
    p = dict(n=184, code=code_pins(), previous_code=N.pins(), sources=h.protocol_pins(),
             cohort_sha256=sha(out/"PUBLIC_COHORT.json"), nomination_seal=sha(N.OUT/"PREDICTIONS_FROZEN.json"),
             arms=list(ARMS), main="full versus the exact four-stage outcome-first direct recheck on 184 public development traces. Who, When and Joint with the archived official parser. Matched four post-seed draws in the five variants and direct reference.",
             evidence="For a same-turn used/transformed or reset edge, verify unique physical input spans end before a distinct output state, and the independently supplied edge quote overlaps the output in meaningful original characters. Merge a nested outcome quote only at one unambiguous physical location. No generic same-step state merging.",
             competition="Both nominated steps must have Reader observations. Authored or executed actions require the precise actor and source step, plus the recorded speaker or an explicit embedded signature in its quote. Project aliases and evaluate graph derivability with AND across each edge's inputs and OR between alternative edges. A present reset yields independent source evidence. Select the unique candidate whose actions reach the observed outcome and whose deletion breaks all represented derivations. Otherwise retain the frozen direct judgment (or seed in the three-stage arms). This is a graph intervention, not a real repair.",
             removals="Remove within-turn edges, nested terminal aliases, both geometric changes, or symmetric competition. The latter accepts a source-bound challenger with any active path. Each consumes exactly the same archived model draws as the direct control. Original direct judgment never sees new graph fields.",
             prefix="three_stage and three_stage_old_geometry skip the final model; use the corresponding graph with original seed fallback. core_budget separately checks each requested prefix before opening its reply, at most3 post-seed calls and 200000 tokens including reservation. The archived Reader output limit is 4096. Report the cap exceptions, logical calls and tokens explicitly.",
             independent="Run the authentic independent numbered nomination first under the same three-call/200000-token cap. If a registered nominee differs from the seed, acquire the authentic candidate-blind outcome. If observed, build two matched action windows and up to two downstream recurrence lookups, plus the locked outcome. Remove both rationales from the model-facing packet, shuffle candidates from the public key, give each equal window size. Input permutation must produce an identical Reader body. Use the same original factual Reader and the three-stage graph decision. An unavailable response is an incomplete case; keep every such case in bounds.",
             guards="The new Reader uses the actual DeepSeek JSON request builder, thinking off, temperature omitted, max4096. On a matched COMPLETE response verify request/response/usage and replay it. A physically COMPLETE-invalid Reader means empty facts. Rejected/missing/unknown responses are never manufactured or replaced by a different call.",
             score="Freeze every decision and the complete case ledger before opening responsibility labels. Compute the number of possible joint hits across unavailable independent-pair responses only afterward. Report decisions for the ten newly reachable cases from the previous study descriptively, without using that information at inference.",
             new_paid_calls=0, actual_historical_billing_cny=None, previous_public_exposure=True)
    save(out/"PROTOCOL.json", p)
    save(out/"PROTOCOL_FROZEN.json", dict(sha256=sha(out/"PROTOCOL.json")))


def verify(out):
    p = load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"] == code_pins() and p["previous_code"] == N.pins() and p["sources"] == h.protocol_pins()
    assert p["nomination_seal"] == sha(N.OUT/"PREDICTIONS_FROZEN.json")
    rows = N.verify(N.OUT)
    assert p["cohort_sha256"] == sha(out/"PUBLIC_COHORT.json") and rows == load(out/"PUBLIC_COHORT.json")
    return rows


def indexed_plan(a, row):
    cid = row["case"]
    folder, public, seed, fee, out_req = a.source(row)
    original = N.project(seed)
    record = dict(case=cid, seed=original, indexed=None, seed_charge=fee, charges=[], request=None)
    charges = record["charges"]
    if row["invalid_frozen_seed"]:
        return dict(record, status="invalid_seed"), None, None
    _, _, _, cards = native.bootstrap(cid, public, seed)
    numbered = a.indexed.request(row, public)
    if not N.fits(charges, numbered[1]):
        return dict(record, status="indexed_budget"), None, None
    candidate, reason, status, charge = a.indexed.receive(row, numbered, cards)
    charges.append(charge)
    record["indexed"] = candidate
    if candidate is None or candidate == original:
        return dict(record, status="same" if candidate else status), None, None
    _, reserve = a.prepare("outcome", out_req)
    if not N.fits(charges, reserve):
        return dict(record, status="outcome_budget"), None, None
    raw, charge = a.reply(folder, "outcome", out_req)
    charges.append(charge)
    fixed = a.api.outcome(public, raw)
    if not fixed:
        return dict(record, status="unobserved_outcome"), None, None
    second = dict(**candidate, reason=reason)
    packet = h.pair_read.build(public, fixed, seed, second, row["public_sha256"], a.api.scope)
    assert packet == h.pair_read.build(public, fixed, second, seed, row["public_sha256"], a.api.scope)
    h.verify_windows(public, packet)
    request = a.reader_request(public, packet)
    body, reserve = a.prepare("reader", request)
    for side in packet["candidates"].values():
        assert side["reason"] == ""
    record.update(request=native.digest(body), reserve=reserve, attempts=len(packet["read_attempts"]),
                  distinct_windows=len(packet["sources"]), candidates={k: N.project(v) for k, v in packet["candidates"].items()},
                  outcome_step=fixed["step"], packet_sha256=native.digest(packet))
    if not N.fits(charges, reserve):
        return dict(record, status="reader_budget"), None, None
    return dict(record, status="request_ready"), packet, request


def graph_plan(a, row):
    folder, public, seed, fee, fixed, packet, raw, flat, original, charges = a.graph_inputs(row)
    decisions = {name: h.rule.compare(packet, flat, raw, **settings) for name, settings in VARIANTS.items()}
    try:
        capped = a.graph_inputs(row, capped=True)
    except h.AdmissionStopped as skip:
        assert charges[:len(skip.charges)] == skip.charges
        limited = dict(status=skip.stage, charges=skip.charges, refused_reservation=skip.reservation)
    else:
        assert capped[-1] == charges and capped[5:9] == (packet, raw, flat, original)
        limited = dict(status="complete", charges=charges)
    public_plan = dict(case=row["case"], seed_charge=fee, charges=charges, decisions=decisions, capped=limited,
                       candidates={k: N.project(v) for k, v in packet["candidates"].items()},
                       old_graph_paths=sorted(original["paths"]), fixed_outcome=bool(packet["outcome_node"]),
                       prefix_sha256=native.digest([packet, flat, original]))
    return public_plan, (folder, public, seed, fee, packet, flat, original)


def plans(out):
    rows = verify(out)
    (out/"PLANNING_STARTED").touch(exist_ok=False)
    a = h.Archive()
    graphs, independent = [], []
    for row in rows:
        plan, _ = graph_plan(a, row)
        graphs.append(plan)
        decision, _, request = indexed_plan(a, row)
        independent.append(decision)
        if request:
            save(out/"local_reader_requests"/row["case"]/"REQUEST.json", request)
    save(out/"GRAPH_PLANS.json", graphs)
    save(out/"INDEPENDENT_PLANS.json", independent)
    ids = [p["request"] for p in independent if p["status"] == "request_ready"]
    (out/"REQUEST_HASHES.txt").write_bytes(("\n".join(sorted(set(ids)))+"\n").encode("ascii"))
    save(out/"PLANS_FROZEN.json", {f: sha(out/f) for f in ("GRAPH_PLANS.json", "INDEPENDENT_PLANS.json", "REQUEST_HASHES.txt")})
    print(json.dumps(dict(cases=len(graphs), independent_requests=len(ids), new_calls=0)), flush=True)


def frozen_plans(out):
    pins = load(out/"PLANS_FROZEN.json")
    assert all(sha(out/f) == value for f, value in pins.items())
    return load(out/"GRAPH_PLANS.json"), load(out/"INDEPENDENT_PLANS.json")


def scan(out):
    verify(out)
    _, indexed = frozen_plans(out)
    ids = {p["request"] for p in indexed if p["status"] == "request_ready"}
    roots = [str(B.ARCHIVE/"runs"), str(B.PROJECT/"runs")]
    args = ["--hidden", "--no-ignore", "-g", "api.json"]
    files = subprocess.run(["rg", "--files", *args, *roots], check=True, capture_output=True, encoding="utf-8").stdout.splitlines()
    hits = {}
    if ids:
        found = subprocess.run(["rg", "-l", *args, "-F", "-f", str(out/"REQUEST_HASHES.txt"), *roots], capture_output=True, encoding="utf-8")
        assert found.returncode in (0, 1), found.stderr
        for file in found.stdout.splitlines():
            for receipt in load(Path(file)).get("receipts", []):
                if receipt.get("request_hash") in ids:
                    hits.setdefault(receipt["request_hash"], []).append(dict(path=file, sha256=sha(Path(file)), status=receipt.get("status")))
    save(out/"LOCAL_RECEIPT_SCAN.json", dict(journals=len(files), inventory_sha256=native.digest(sorted(files)), needed=len(ids), hits=hits))
    print(json.dumps(dict(journals=len(files), needed=len(ids), matched=len(hits))), flush=True)


def parsed_candidate(a, candidate, filename):
    if not candidate:
        return None
    return a.api.parse_answer(dict(**N.project(candidate), reason="Source-bound responsibility candidate."), filename)[0]


def selected(a, packet, verdict, public, seed, row, fallback):
    side = verdict["side"]
    if not side:
        return fallback, None
    cand = packet["candidates"][side]
    original = public["history"][cand["step"]]["content"]
    proof = verdict["evidence"][side]["citation"]
    assert (cand["agent"], cand["step"]) == (proof["agent"], proof["step"])
    start, end = proof["start"], proof["end"]
    text = original[start:end]
    assert 0 <= start < end <= len(original) and hashlib.sha256(text.encode()).hexdigest() == proof["sha256"]
    if proof["binding"] == "recorded_speaker" and seed:
        bound, history, _, _ = native.bootstrap(row["case"], public, seed)
        target = N.project(cand)
        registered, status, _ = N.commit(bound, history, target, dict(start=start, end=end, kind="source_action"),
                                          "The registered action is linked to the observed result by the Reader evidence.")
        assert status == "committed" and registered == target
    return parsed_candidate(a, cand, row["filename"]), proof


def run(out, audit=False):
    rows = verify(out)
    old_graphs, old_pairs = frozen_plans(out)
    ledger = load(out/"LOCAL_RECEIPT_SCAN.json")
    if audit:
        pins = load(out/"PREDICTIONS_FROZEN.json")
        assert all(sha(out/n) == pin for n, pin in pins.items())
        previous = load(out/"PREDICTIONS.json")
    else:
        (out/"RUN_STARTED").touch(exist_ok=False)
    a = h.Archive()
    output = []
    for i, row in enumerate(rows):
        cid = row["case"]
        plan, real = graph_plan(a, row)
        assert old_graphs[i] == plan and cid == old_pairs[i]["case"]
        folder, public, seed, fee, packet, flat, old_graph = real
        seed_value = a.api.parse_answer(seed, row["filename"])[0]
        # Finish all three-stage decisions before opening this case's fourth-stage response.
        graph_values = {}
        for name, verdict in plan["decisions"].items():
            graph_values[name] = selected(a, packet, verdict, public, seed, row, seed_value)
        baseline, last = a.final(row, folder, public, seed, packet, flat, old_graph)
        choice = baseline["parsed"]
        arms = {n: dict(parsed=(graph_values[n][0] if v["side"] else choice), citation=graph_values[n][1])
                for n, v in plan["decisions"].items()}
        for name, val, cite in (("direct_reference", choice, None), ("seed", seed_value, None),
                                ("three_stage", *graph_values["full"]), ("three_stage_old_geometry", *graph_values["old_geometry"])):
            arms[name] = dict(parsed=val, citation=cite)
        arms["core_budget"] = arms["three_stage"] if plan["capped"]["status"] == "complete" else arms["seed"]
        ip, paired, req = indexed_plan(a, row)
        assert ip == old_pairs[i]
        independent = dict(status=ip["status"], parsed=seed_value, citation=None, charges=ip["charges"])
        if req:
            assert req == load(out/"local_reader_requests"/cid/"REQUEST.json")
            candidates = ledger["hits"].get(ip["request"], [])
            completed = [c for c in candidates if c["status"] == "COMPLETE"]
            assert len(completed) <= 1, "Multiple model draws require a prespecified selection policy."
            if completed:
                src = completed[0]
                journal = Path(src["path"])
                assert sha(journal) == src["sha256"]
                reader, fee_reader = a.physical("reader", req, journal)
                flat_new, _ = a.api.facts(paired, reader)
                v = h.rule.compare(paired, flat_new, reader)
                value, proof = selected(a, paired, v, public, seed, row, seed_value)
                independent = dict(status="completed_reader", parsed=value, citation=proof, charges=[*ip["charges"], fee_reader])
            else:
                independent.update(status="unavailable_reader", parsed=None)
        record = dict(case=cid, phase=row["phase"], group=row["group"], seed_charge=fee, prefix=plan["charges"],
                      last=last, capped=plan["capped"], arms=arms, independent=independent)
        if audit:
            assert record == previous[i], cid
        output.append(record)
    if not audit:
        save(out/"PREDICTIONS.json", output)
        save(out/"PREDICTIONS_FROZEN.json", {n:sha(out/n) for n in ("PROTOCOL.json","PLANS_FROZEN.json","LOCAL_RECEIPT_SCAN.json","PREDICTIONS.json")})
    else:
        observed = dict(passed=True, n=len(output), case_arms=len(output)*len(ARMS),
                        historical_model_stages_rebuilt=len(output)*4, actual_seed_receipts=len(output),
                        indexed_status=dict(Counter(r["independent"]["status"] for r in output)),
                        source_window_swap_verified=sum(p["status"] in ("reader_budget","request_ready") for p in old_pairs),
                        capped_admission=dict(Counter(r["capped"]["status"] for r in output)),
                        protocol_sha256=sha(out/"PROTOCOL.json"), prediction_sha256=sha(out/"PREDICTIONS.json"),
                        graph_plans_sha256=sha(out/"GRAPH_PLANS.json"), independent_plans_sha256=sha(out/"INDEPENDENT_PLANS.json"),
                        physical_new_calls=0)
        save(out/"OFFLINE_AUDIT.json", observed)
        print(json.dumps(observed), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare", "plan", "scan", "run", "audit"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    folder = args.out.resolve()
    with ExitStack() as offline:
        for key in ("connect", "connect_ex"):
            offline.enter_context(patch.object(socket.socket, key, side_effect=AssertionError("Offline study")))
        if args.phase == "prepare":
            prepare(folder)
        elif args.phase == "plan":
            plans(folder)
        elif args.phase == "scan":
            scan(folder)
        else:
            run(folder, args.phase == "audit")
