"""Matched public-source TRAIL evaluation with a separate discovery call and a blinded verifier."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/trail_discovery_verification_20261120_01"
PREVIOUS = ROOT / "runs/open_candidates_20261120_01"
TRANSFER = ROOT / "runs/cross_task_one_read_20261120_01"
_policy_spec = spec_from_file_location("trail_discovery_edits", HERE / "policy.py")
p = module_from_spec(_policy_spec)
_policy_spec.loader.exec_module(p)
sys.path.insert(0, str(HERE.parent / "open_candidates_20261120"))
import open_read as source
import static_open as old
from open_settings import io
import target_inputs

READERS = ("blind", "visible")
ARMS = ("blind_graph", "visible_graph", "blind_direct", "expert_graph")
POLICY_FILES = ("policy.py", "run_study.py", "METHOD.md")


def registration():
    api = io.enable_wire(False)
    with old.blinded(api, False):
        _, catalog, taxonomy = target_inputs.trail_context()
        saved = io.read(TRANSFER / "TARGET_PREFIXES.json")["trail"]
        assert io.key(saved) == io.key(target_inputs.prefixes()["trail"])
        folds = io.read(io.VALUES / "PROTOCOL.json")["folds"]
        confirm = set(folds["confirm"])
        assert len(catalog) == 117 and len(confirm) == 77 and confirm <= catalog.keys()
        sample, seeds = {}, {}
        for case in sorted(catalog):
            trace = target_inputs.trace_for("trail", case)
            rows = source.exposure(trace)
            count = sum(len(s) for row in rows for _, s in row["pieces"])
            assert count == min(48000, trace.length)
            sample[case] = dict(raw_blob=catalog[case]["raw_blob"], events=len(rows),
                                sources=io.key(rows), visible=count, total=trace.length,
                                phase="evaluation" if case in confirm else "development",
                                stratum="complete" if count == trace.length else "excerpt")
            seeds[case] = {d: io.key(saved[d][case]) for d in ("M", "N")}
        ids = [m["id_hash"] for group in saved.values() for rec in group.values() for m in rec["meters"]
               if m.get("id_hash")]
        assert len(ids) == len(set(ids))
        assert all(len(rec["meters"]) == 5 for group in saved.values() for rec in group.values())
        io.save(OUT / "INPUTS.json", dict(sample=sample, seeds=seeds))
        pins = {name: io.sha(HERE / name) for name in POLICY_FILES}
        upstream = {file.name: io.sha(file) for file in (
            io.TRAIL / "scripts/front.py", io.TRAIL / "TAXONOMY.json", io.VALUES / "PROTOCOL.json",
            TRANSFER / "TARGET_PREFIXES.json", Path(io.__file__), Path(source.__file__), Path(target_inputs.__file__))}
        io.save(OUT / "REGISTRATION.json", dict(sources=pins, input_hash=io.sha(OUT / "INPUTS.json"),
                dependencies=upstream, historical_valid=len(ids), trials=2, traces=117,
                full_text=sum(v["total"] == v["visible"] for v in sample.values()),
                cap=old.CAP, discovery=p.MAX_FINDINGS, offered=p.MAX_OFFERS, edits=p.MAX_EDITS))
    print("Frozen", len(sample), "public traces,", len(ids), "prior receipts,", pins["policy.py"], flush=True)


def registered():
    reg = io.read(OUT / "REGISTRATION.json")
    locks = dict(reg["sources"])
    if (OUT / "IMPORT_FIX.json").exists():
        fix = io.read(OUT / "IMPORT_FIX.json")
        assert fix["original_registration"] == io.sha(OUT / "REGISTRATION.json")
        locks["run_study.py"] = fix["new_runner"]
    assert all(io.sha(HERE / k) == v for k, v in locks.items())
    assert reg["input_hash"] == io.sha(OUT / "INPUTS.json")
    return io.read(OUT / "INPUTS.json")


def import_check():
    """Verify transport and study modules coexist before any network operation."""
    api = io.enable_wire(False)
    raw, meter = io.call(api, OUT / "unissued_check", p.DISCOVERY, {}, False, remaining=0)
    assert raw == {} and meter["status"] == "cap" and meter["reserve"] > 0
    assert not (OUT / "wire").exists()
    io.save(OUT / "IMPORT_FIX.json", dict(original_registration=io.sha(OUT / "REGISTRATION.json"),
            new_runner=io.sha(HERE / "run_study.py"), policy=io.sha(HERE / "policy.py"), new_requests_before_fix=0,
            reason="Give the pure TRAIL policy an isolated module name; validate the existing native transport with zero available tokens. Inputs, prompts, thresholds and scoring are unchanged."))


def model_call(api, live, draw, case, stage, prompt, payload, available):
    dest = OUT / "wire" / draw / case / stage
    raw, meter = io.call(api, dest, prompt, payload, live, available)
    assert meter["debit"] <= available
    if meter["status"] == "complete":
        assert meter["usage"]["total_tokens"] == meter["debit"]
    return raw, meter


def run_case(api, live, draw, case, spec, prefix, taxonomy, selected=None):
    assert spec["seeds"][case][draw] == io.key(prefix)
    trace = target_inputs.trace_for("trail", case)
    rows = source.exposure(trace)
    assert io.key(rows) == spec["sample"][case]["sources"]
    positions = {r["identifier"]: i for i, r in enumerate(trace.events)}
    labels = taxonomy["categories"]
    floor, fifth = prefix["default"], prefix["expert"]
    draft = {f"D{i}": a for i, a in enumerate(floor)}
    basic = dict(sources=rows, categories=labels, definitions=taxonomy["definitions"])
    shown = p.public_pairs(draft, positions)
    remaining = old.CAP - sum(m["debit"] for m in prefix["meters"])
    assert remaining >= 0
    prefix_ledger = {m["id_hash"] for m in prefix["meters"] if m.get("id_hash")}
    def bound(event, quote):
        return source.locate({"event": event, "quote": quote}, trace, rows)
    def store_call(stage, packet, prompt, budget, transform):
        raw, meter = model_call(api, live, draw, case, stage, prompt, packet, budget)
        if meter.get("id_hash"):
            assert meter["id_hash"] not in prefix_ledger
        return dict(response=transform(raw), meter=meter, payload=io.key(packet))
    # Counterfactual arms share real calls within a trajectory, never combine their information.
    first = selected or (READERS[int(io.key([draw, case])[:8], 16) % 2])
    readers = [first, *(r for r in READERS if r != first)]
    discoveries, verify = {}, {}
    for reader in readers:
        packet = dict(basic, draft=shown) if reader == "visible" else basic
        prompt = p.DISCOVERY + (p.DRAFT_VISIBLE if reader == "visible" else "")
        found = store_call(reader, packet, prompt, remaining, lambda raw: p.ordered_pairs(raw, trace, labels))
        discoveries[reader] = found
        offered_by_type = {
            "graph": p.make_pool(floor, found["response"], fifth, positions, labels, case + draw)}
        kinds = ["graph"]
        if reader == "blind":
            # Graph and direct see byte-identical patient evidence, options and draft.
            kinds += ["direct", "expert"]
            offered_by_type["direct"] = offered_by_type["graph"]
            offered_by_type["expert"] = p.make_pool(floor, [], fifth, positions, labels, case + draw)
        if selected is None and reader == "blind" and int(io.key([draw, case, "orders"])[-1], 16) % 2:
            kinds.reverse()
        for kind in kinds:
            arm = "expert_graph" if kind == "expert" else reader + "_" + kind
            pool = offered_by_type[kind]
            packet = dict(basic, draft=shown, offers=p.public_pairs(pool, positions))
            prompt = p.REVIEW + (p.INDEPENDENT if kind == "direct" else p.CONTEST)
            check = store_call(arm, packet, prompt, remaining - found["meter"]["debit"],
                               lambda raw: p.read_verdicts(raw, pool, draft, positions, bound))
            outcome, accepted = p.edits(draft, pool, check["response"])
            verify[arm] = dict(**check, offers=pool, value=outcome, accepted=accepted)
    assert verify["blind_graph"]["payload"] == verify["blind_direct"]["payload"]
    assert set(verify) == set(ARMS)
    record = dict(discovery=discoveries, verification=verify, first=first, selected=selected)
    rel = Path(draw) / (case + ".json")
    if not live:
        assert record == io.read(OUT / "live" / rel), rel
    io.save(OUT / ("live" if live else "replay") / rel, record)


def study(phase, live, workers):
    spec = registered()
    prefixes = io.read(TRANSFER / "TARGET_PREFIXES.json")["trail"]
    api = io.enable_wire(live)
    target_inputs.trail_context()
    taxonomy = target_inputs.trail_context()[2]
    learned = io.read(OUT / "ROUTES.json") if phase == "evaluation" else {}
    if learned:
        assert learned["parents"] == dev_hashes(spec)
    with old.blinded(api, live):
        def process(job):
            draw, case = job
            stratum = spec["sample"][case]["stratum"]
            route = learned["routes"][draw][stratum]["reader"] if learned else None
            run_case(api, live, draw, case, spec, prefixes[draw][case], taxonomy, route)
        jobs = [(d, c) for c, v in spec["sample"].items() if v["phase"] == phase for d in ("M", "N")]
        io.threaded(process, jobs, workers, ("live " if live else "replay ") + phase)


def dev_hashes(spec):
    return {d: io.key([io.sha(OUT / "live" / d / (c + ".json")) for c, v in spec["sample"].items()
                       if v["phase"] == "development"]) for d in ("M", "N")}


def learn():
    spec = registered()
    prefix = io.read(TRANSFER / "TARGET_PREFIXES.json")["trail"]
    routes = {}
    for d in ("M", "N"):
        routes[d] = {}
        for stratum in ("complete", "excerpt"):
            signal = Counter({r: 0 for r in READERS})
            cases = [c for c, v in spec["sample"].items() if v["phase"] == "development" and v["stratum"] == stratum]
            for c in cases:
                rel = Path(d) / (c + ".json")
                assert io.sha(OUT / "live" / rel) == io.sha(OUT / "replay" / rel)
                rec = io.read(OUT / "live" / rel)
                for r in READERS:
                    ver = rec["verification"][r + "_graph"]
                    sig = p.evidence_utility(rec["discovery"][r]["response"], prefix[d][c]["expert"],
                                             prefix[d][c]["default"], ver["offers"], ver["accepted"])
                    signal[r] += sig
            winner = "visible" if len(cases) >= 6 and signal["visible"] > signal["blind"] else "blind"
            routes[d][stratum] = dict(reader=winner, totals=dict(signal), trajectories=len(cases))
    io.save(OUT / "ROUTES.json", dict(routes=routes, parents=dev_hashes(spec)))
    print("Label-free development routing", routes, flush=True)


def seal():
    spec = registered()
    learned = io.read(OUT / "ROUTES.json")
    assert learned["parents"] == dev_hashes(spec)
    counts, tokens, reserved = Counter(), Counter(), Counter()
    prior = io.read(TRANSFER / "TARGET_PREFIXES.json")["trail"]
    historic = {m["id_hash"] for rows in prior.values() for rec in rows.values() for m in rec["meters"] if m.get("id_hash")}
    ids, digests = set(), {}
    for draw in ("M", "N"):
        hashes = []
        for case, entry in spec["sample"].items():
            rel = Path(draw) / (case + ".json")
            h = io.sha(OUT / "live" / rel)
            assert h == io.sha(OUT / "replay" / rel)
            hashes.append(h)
            rec = io.read(OUT / "live" / rel)
            if entry["phase"] == "evaluation":
                assert rec["selected"] == rec["first"] == learned["routes"][draw][entry["stratum"]]["reader"]
            for stage, resp in {**rec["discovery"], **rec["verification"]}.items():
                m = resp["meter"]
                counts[m["status"]] += 1
                if m["status"] == "complete":
                    box = OUT / "wire" / draw / case / stage / "slot_00"
                    raw, = box.glob("attempt_*/WIRE_RESPONSE_1.json")
                    reply = io.read(raw)
                    assert reply["model"] == "deepseek-flash" and io.hash_bytes(reply["id"].encode()) == m["id_hash"]
                    assert m["id_hash"] not in ids and m["id_hash"] not in historic
                    ids.add(m["id_hash"])
                    u = reply["usage"]
                    assert m["debit"] == u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        tokens[k] += u[k]
                elif m["status"] == "unknown":
                    reserved[stage] += m["debit"]
        digests[draw] = io.key(hashes)
    assert sum(counts.values()) == 117 * 2 * (len(READERS) + len(ARMS))
    io.save(OUT / "SEALED.json", dict(cases=digests, routes=io.sha(OUT / "ROUTES.json"),
                registration=io.sha(OUT / "REGISTRATION.json"), counts=dict(counts), usage=dict(tokens),
                unresolved_debits=dict(reserved), historical_unique=len(historic), historical_slots=117*2*5))
    print("Sealed before grading", dict(counts), dict(tokens), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("register", "check-import", "live", "replay", "learn", "seal"))
    cli.add_argument("--phase", choices=("development", "evaluation"), default="development")
    cli.add_argument("--workers", type=int, choices=range(1, 33), default=18)
    args = cli.parse_args()
    if args.command == "register":
        registration()
    elif args.command == "check-import":
        import_check()
    elif args.command == "learn":
        learn()
    elif args.command == "seal":
        seal()
    else:
        study(args.phase, args.command == "live", args.workers)
