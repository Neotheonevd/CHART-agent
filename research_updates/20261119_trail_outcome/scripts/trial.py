"""Freeze source-bound final calls, retain real receipts and seal label-blind predictions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys

import evidence
import verdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/trail_outcome117_20261119_01"
sys.path.insert(0, str(HERE.parent / "trail_local_contest_20261118"))
import run_trial as base
from common import DATA, PROMPT_SOURCE, PROMPT_BLOB, normalized_source
from runtime import UPSTREAM, HTTPConfig, blob, configure, load, save, sha

PARENT, ORIGINAL, RT = base.PARENT, base.ORIGINAL, base.RT
ADAPTER = UPSTREAM / "v28_upgrade/v28_rsi/benchmarks.py"
FOLDS = ROOT / "runs/trail_open_nomination24_20261118_01/PROTOCOL.json"


def pins():
    files = [HERE / name for name in ("evidence.py", "verdict.py", "trial.py")]
    files += [ADAPTER, Path(base.__file__), base.SRC / "trail_full148_20261116/transport.py",
              base.SRC / "trail_collaborator117_20261117/runtime.py", base.SRC / "trail_bound_source117_20261117/study_bound.py"]
    return {p.relative_to(ROOT.parent).as_posix(): sha(p) for p in files}


def taxon_definitions():
    source = normalized_source(PROMPT_SOURCE, PROMPT_BLOB)
    taxonomy = source.split("# Taxonomy", 1)[1].split("#", 1)[0]
    result = {}
    for category in RT.CATEGORIES:
        match = re.search(re.escape(category) + r"\s*\(([^\n]+?)\)\s*(?:\n|$)", taxonomy)
        if match:
            result[category] = match.group(1).strip()
    return result


def make_packet(row, floor, render, definitions):
    case = row["case"]
    events = load(PARENT / row["file"])
    assert sha(PARENT / row["file"]) == row["sha256"]
    source = DATA / row["path"]
    assert sha(source) == row["input_sha256"] and blob(source.read_bytes()) == row["input_blob"]
    folder = PARENT / "cases" / case
    prior = json.loads(load(folder / "full/call_02/REQUEST.json")["messages"][1]["content"])
    catalogue = json.loads(load(folder / "shared_draft/call_00/REQUEST.json")["messages"][1]["content"])["span_catalogue"]
    reads = load(folder / "full/PROCESS.json")["reads"]
    assert len(reads) <= 32 and len(prior["reader_evidence"]) == len(reads)
    assert [(x["span"], x["quote"]) for x in reads] == [(x["span"], x["quote"]) for x in prior["reader_evidence"]]
    assert [(i["location"], i["category"]) for i in prior["draft"]] == [(e["location"], e["category"]) for e in floor["errors"]]
    nodes, ends, atoms, ids = evidence.project(events, load(source), catalogue, reads, render, RT.SIGNAL)
    def nominations(rows):
        return [dict(node=ids[r["location"]], category=r["category"], hypothesis=r["description"][:200]) for r in rows]
    packet = dict(categories=list(RT.CATEGORIES), definitions=definitions, nodes=nodes, observed_task_and_submission=ends,
                  draft=nominations(prior["draft"]), earlier_suggestions=nominations(prior["expert_candidates"]))
    RT.reject_gold(packet)
    assert len(packet["draft"]) == len(floor["errors"]) and all(e["evidence"] in events[int(p["node"][1:])]["content"]
        for e, p in zip(floor["errors"], packet["draft"], strict=True))
    return dict(packet=packet, atoms=atoms, floor=floor), events


def prefix_for(case):
    prefix = []
    for role, idx in base.PREFIX:
        rel = Path("cases") / case / role / f"call_{idx:02d}"
        origin = PARENT if (role, idx) == ("full", 1) else ORIGINAL
        rec = base.verify_origin(RT, origin / rel)
        assert load(PARENT / rel / "REQUEST.json") == load(origin / rel / "REQUEST.json")
        assert load(PARENT / rel / "RESULT.json") == load(origin / rel / "RESULT.json")
        prefix.append(dict(role=role, index=idx, request=rec["request_hash"], response=rec["files"]["WIRE_RESPONSE_1.json"], tokens=rec["logical_tokens"]))
    return prefix


def prepare():
    assert not (OUT / "PROTOCOL_FROZEN.json").exists() and not (OUT / "network").exists()
    assert load(PARENT / "OFFLINE_REPLAY_AUDIT.json")["passed"]
    for origin in (PARENT, ORIGINAL):
        for filename, digest in load(origin / "FROZEN.json").items():
            assert sha(origin / filename) == digest
    render = evidence.public_renderer(ADAPTER)
    defs = taxon_definitions()
    assert set(defs) <= set(RT.CATEGORIES) and len(defs) >= 12
    cohort = load(PARENT / "COHORT.json")
    folds = load(FOLDS)["folds"]
    assert len(cohort) == len(set(r["case"] for r in cohort)) == 117
    assert sorted(sum(folds.values(), [])) == sorted(r["case"] for r in cohort)
    unknown = set(load(PARENT / "HISTORICAL_UNKNOWN_HASHES.json"))
    rows, registered = [], set()
    for row in cohort:
        case = row["case"]
        folder = PARENT / "cases" / case
        floor = load(folder / "PREDICTION.json")["local_floor"]["prediction"]
        bundle, events = make_packet(row, floor, render, defs)
        prefix = prefix_for(case)
        prefix_tokens = sum(p["tokens"] for p in prefix)
        path = OUT / "inputs" / (case + ".json")
        save(path, bundle)
        requests = {}
        for mode in verdict.ARMS:
            req = verdict.request(bundle["packet"], mode)
            body, reserve = base.TRANSPORT.prepare(req)
            h = RT.digest(body)
            assert h not in unknown and 0 < reserve <= 300000 and prefix_tokens + reserve <= base.CAP
            existing = OUT / "requests" / (h + ".json")
            if existing.exists():
                assert load(existing) == req
            else:
                save(existing, req)
            requests[mode] = dict(hash=h, reserve=reserve)
            # Real decoder must leave the verified four-call draft intact on an empty verdict.
            assert verdict.apply(floor, bundle["packet"], bundle["atoms"], mode, {"edits": []}, events,
                                 RT.validate_native_output)[0] == floor
        assert set(r["hash"] for r in requests.values()).isdisjoint(registered)
        registered.update(r["hash"] for r in requests.values())
        packet = bundle["packet"]
        roles = Counter(e["field"] for e in packet["observed_task_and_submission"])
        rows.append(dict(case=case, reference_case=row["reference_case"], events=row["file"], events_sha256=row["sha256"],
                         raw_blob=row["input_blob"], input_sha256=sha(path), prefix=prefix, prefix_tokens=prefix_tokens,
                         nodes=len(events), nodes_with_local_observation=sum(bool(n["observations"]) for n in packet["nodes"]),
                         endpoint_fields=dict(roles), atom_count=len(bundle["atoms"]), requests=requests))
    protocol = dict(method="Conditional seventh-call field-bound error adjudication on all GAIA traces", cases=rows,
        folds=folds, code=pins(), cohort=sha(PARENT / "COHORT.json"), original_frozen=sha(ORIGINAL / "FROZEN.json"),
        parent_frozen=sha(PARENT / "FROZEN.json"), taxonomy_prompt_git_blob=PROMPT_BLOB, physical_requests=len(registered),
        arms=list(verdict.ARMS), prefix_calls=6, max_logical_calls=7, logical_token_cap=base.CAP, per_request_cap=300000,
        model="deepseek-flash", temperature=0, thinking="disabled", max_output_tokens=4096,
        design="Six verified actual historical responses shared within each trace. The per-case local draft follows the first four. Prior relation specialist suggestions and its chosen reads follow calls five and six. No output of the historical seventh call enters the candidate. Real seventh calls are regenerated for each intervention. Each arm pays for its prefix. The archived seven-call collaborator and later schema-fixed predictions are comparison arms. No online state updates during this final-slot study.",
        evidence="Every quoted byte belongs to a previously admitted public draft-catalogue window or one of the existing maximum 32 final reader windows. Raw attributes exclusively identify output, input argument and received history boundaries; root metadata, labels and private tool fields are excluded. Some snippets are newly combined. Source span order and parent topology come from the shared catalogue. The root task, agent/tool return and any detached model final are separately labelled observations, never a trusted target answer.",
        ablations="Omit dedicated terminal packet (incidentally visible local answers may persist); hide field-role labels on local snippets while preserving their text and the terminal packet; replace local competitive instructions with independent assessment while retaining the exact packet. Each evaluates only final adjudication. Same response schema, sparse edit caps, quote checks. Fallen or malformed calls retain the four-call draft. Separately list cases whose four live calls all completed.",
        evaluation="Freeze every prediction hash before opening any labels. Primary official macro location/category joint and macro pair precision on full117 and the prespecified complement77; require joint increase and nondecreasing precision versus schema-fixed parent on both to advance. Report paired wins/losses, gained/lost correct and false pairs, category F1, per-case paired 95% bootstrap intervals and final-call ablations; all tasks had prior development exposure. No 'unseen' or SOTA claim.",
        accounting="No resubmission of a dispatched or uncertain request. One logical slot per arm, dedicated durable journal; monitor bounds and stop dispatch on repeated service failure. Retain unresolved liability separately from observed total_tokens. Supplier RMB billing unavailable.")
    save(OUT / "PROTOCOL.json", protocol)
    save(OUT / "PROTOCOL_FROZEN.json", {"sha256": sha(OUT / "PROTOCOL.json")})
    print(json.dumps(dict(cases=len(rows), requests=len(registered), nodes=sum(r["nodes"] for r in rows),
                          usable=sum(r["nodes_with_local_observation"] for r in rows),
                          endpoint=sum(bool(r["endpoint_fields"]) for r in rows))), flush=True)


def protocol():
    path = OUT / "PROTOCOL.json"
    p = load(path)
    assert sha(path) == load(OUT / "PROTOCOL_FROZEN.json")["sha256"] and pins() == p["code"]
    assert sha(PARENT / "COHORT.json") == p["cohort"]
    return p


def snapshot(h):
    folder = OUT / "network" / h
    ledger = load(folder / "api.json")
    if not ledger["receipts"]:
        raise RuntimeError("Empty network journal requires investigation: " + h)
    rec, = ledger["receipts"]
    assert rec["request_hash"] == h and not rec.get("automatic_retry")
    if rec["status"] == "COMPLETE":
        return base.receipt(OUT, h)
    assert rec["status"] in ("UNKNOWN", "IN_FLIGHT", "REJECTED_INPUT_LIMIT")
    return rec, {}


def send(item):
    h, reserve = item
    folder = OUT / "network" / h
    if not (folder / "api.json").exists():
        req = load(OUT / "requests" / (h + ".json"))
        body, requested = base.TRANSPORT.prepare(req)
        assert RT.digest(body) == h and requested == reserve
        provider = RT.HTTPDiagnosisProvider(HTTPConfig(dry_run=False, max_calls=1, max_total_tokens=reserve,
            max_output_tokens=4096, timeout_seconds=120, journal_path=str(folder / "api.json"), retain_response_body=True))
        try:
            provider.generate(req)
        except (ValueError, RuntimeError):
            snapshot(h)
    return snapshot(h)[0]["status"]


def live(workers):
    p = protocol()
    os.environ["COREX_ENV_FILE"] = str(ROOT / ".env")
    configure()
    by_hash = {v["hash"]: v["reserve"] for row in p["cases"] for v in row["requests"].values()}
    assert len(by_hash) == p["physical_requests"]
    pending = [(h, reserve) for h, reserve in by_hash.items() if not (OUT / "network" / h / "api.json").exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(pending), workers):
            status = list(pool.map(send, pending[i:i + workers]))
            print("finished slots", len(by_hash) - len(pending) + i + len(status), "/", len(by_hash), dict(Counter(status)), flush=True)
            if len(status) >= 3 and all(s != "COMPLETE" for s in status):
                raise RuntimeError("Dispatch stopped on a whole block of unsuccessful calls; inspect transport before continuing new slots")


def seal():
    p = protocol()
    predictions, receipts, activity = {}, {}, {}
    for row in p["cases"]:
        case = row["case"]
        path = OUT / "inputs" / (case + ".json")
        assert sha(path) == row["input_sha256"] and sha(PARENT / row["events"]) == row["events_sha256"]
        bundle, events = load(path), load(PARENT / row["events"])
        predictions[case], activity[case] = {}, {}
        for mode, spec in row["requests"].items():
            h = spec["hash"]
            req = verdict.request(bundle["packet"], mode)
            assert load(OUT / "requests" / (h + ".json")) == req
            body, reserve = base.TRANSPORT.prepare(req)
            assert RT.digest(body) == h and spec["reserve"] == reserve
            rec, answer = snapshot(h)
            closed = rec["status"] == "COMPLETE"
            tokens = rec["usage"]["total_tokens"] if closed else 0
            liability = 0 if closed else rec["reserved_tokens"]
            assert tokens + liability + row["prefix_tokens"] <= base.CAP
            receipts[h] = dict(status=rec["status"], request=h, response=rec.get("response_sha256"),
                               response_id_sha=RT.digest(rec["response_id"]) if rec.get("response_id") else None,
                               tokens=tokens, reserved_if_unreported=liability, valid=rec.get("output_valid"),
                               model=rec.get("response_model"), fingerprint=rec.get("system_fingerprint"))
            pred, actions, rejected = verdict.apply(bundle["floor"], bundle["packet"], bundle["atoms"], mode, answer, events,
                                                     RT.validate_native_output)
            predictions[case][mode] = pred
            activity[case][mode] = dict(accepted=actions, rejected=rejected, status=rec["status"], tokens=tokens,
                                       logical_tokens=row["prefix_tokens"] + tokens, unknown_reserve=liability)
    ids = [v["response_id_sha"] for v in receipts.values() if v["response_id_sha"]]
    assert len(ids) == len(set(ids)) and len(receipts) == p["physical_requests"]
    for name, obj in (("PREDICTIONS.json", predictions), ("ACTIVITY.json", activity), ("RECEIPTS_HASHED.json", receipts)):
        target = OUT / name
        if target.exists():
            assert load(target) == json.loads(json.dumps(obj))
        else:
            save(target, obj)
    save(OUT / "FROZEN.json", {n: sha(OUT / n) for n in ("PROTOCOL.json", "PREDICTIONS.json", "ACTIVITY.json", "RECEIPTS_HASHED.json")})
    print("sealed", len(predictions), "traces; receipts", dict(Counter(v["status"] for v in receipts.values())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "live", "seal"))
    parser.add_argument("--workers", default=12, type=int, choices=range(1, 25))
    args = parser.parse_args()
    if args.stage == "live":
        live(args.workers)
    elif args.stage == "prepare":
        prepare()
    else:
        seal()
