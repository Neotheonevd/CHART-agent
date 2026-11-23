"""Offline recovery of the frozen O/P runner and its final transport journals."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from unittest.mock import patch

import fresh_full as full
from fresh_full import io

ROOT = full.OUT
DEFAULT = ROOT / "offline_recovery_20261123" / "full"
FIXTURE = "88c63c780aba1f23c3c5345aa340d7e2"


@dataclass(frozen=True)
class Paths:
    dest: Path
    score_replay: bool = False

    def __truediv__(self, name):
        path = Path(name)
        if path.parts[0] == "replay" or (self.score_replay and path.parts[0] == "live"):
            return self.dest / "replay" / Path(*path.parts[1:])
        if path.name == "FRESH_SEALED.json":
            return self.dest / path
        return ROOT / path


class Mismatch(BaseException):
    """Keep evidence mismatches from becoming normal model failure fallbacks."""


def check(condition, context):
    if not condition:
        raise Mismatch(str(context))


def same_tree(replay, recorded):
    fresh = {p.relative_to(replay) for p in replay.rglob("*.json")}
    original = {p.relative_to(recorded) for p in recorded.rglob("*.json")}
    check(fresh == original, (recorded, sorted(original - fresh), sorted(fresh - original)))
    for rel in sorted(original):
        check(io.sha(replay / rel) == io.sha(recorded / rel), recorded / rel)
    return dict(files=len(original), digest=io.key([[str(p.as_posix()), io.sha(replay / p)]
                                                     for p in sorted(original)]))


def gate_type(front):
    class ArchivedGate(front.Gate):
        """Verify requests first and intervene only at two unobservable decisions."""

        def generate(self, folder, request):
            key = folder.parent.name, folder.name
            source = ROOT / "live" / self.draw / "peer/cases" / self.case / Path(*key)
            body, reserve = front.TRANSPORT.prepare(request)
            digest = front.digest(body)
            check((source / "REQUEST.json").is_file() and request == io.read(source / "REQUEST.json"), source)
            local = self.bank() / digest
            sibling = self.out / "wires" / ("P" if self.draw == "O" else "O") / self.case / digest
            expected_path = source / "CACHE.json"
            entry = dict(request=digest, reserve=reserve, request_file_sha256=io.sha(source / "REQUEST.json"))
            self.audit["/".join(key)] = entry
            if not expected_path.exists():
                # The historical request file survived, but its own ledger was
                # still empty and native Model wrote cost without a CACHE file.
                journal = io.read(local / "api.json")
                check(not journal["receipts"] and journal["calls"] == journal["used_tokens"] ==
                      journal["unknown_reserved_tokens"] == 0 and not (sibling / "api.json").exists() and
                      digest not in self.blocked_hashes, source)
                entry.update(evidence="historical_unmetered_abort", journal=io.sha(local / "api.json"))
                raise RuntimeError("Historical first call aborted without a meter")

            expected = io.read(expected_path)
            if expected["status"] == "PREVIOUSLY_UNRESOLVED" and (sibling / "api.json").is_file():
                _, other = front.inspect_receipt(sibling, digest, reserve)
                check(not (local / "api.json").exists() and digest not in self.blocked_hashes, source)
                entry.update(opposite_terminal=other["status"], opposite_journal=io.sha(sibling / "api.json"))
                if other["status"] == "COMPLETE":
                    # The terminal sibling cannot recreate its earlier visible state.
                    # Reconstruct the historical stop, without using its response.
                    meter = dict(hash=digest, status="PREVIOUSLY_UNRESOLVED", tokens=0, liability=0, reserve=reserve)
                    check(meter == expected, source)
                    entry.update(evidence="historical_opposite_stop", status=meter["status"])
                    front.save(folder / "CACHE.json", meter)
                    self.stop = True
                    raise RuntimeError("Recorded unavailable response")

            raw, meter = super().call(request, 300000)
            check(meter == expected, (source, meter, expected))
            entry.update(evidence=("terminal_cross_draw_stop" if meter["status"] == "PREVIOUSLY_UNRESOLVED"
                                   else "same_draw_journal"), status=meter["status"])
            if (local / "api.json").is_file():
                entry["journal"] = io.sha(local / "api.json")
            front.save(folder / "CACHE.json", meter)
            if meter["status"] != "COMPLETE":
                self.stop = True
                raise RuntimeError("Recorded unavailable response")
            if not meter.get("valid", True):
                raise ValueError("Recorded invalid JSON response")
            return raw

    return ArchivedGate


def replay_case(front, paths, conditional):
    archived_gate = gate_type(front)

    def work(live, api, source_front, row, draw, state, tax, blocked):
        check(live is False and source_front is front, "Only offline replay is available")
        gates = []

        def gate(out, which, case, hashes, can_send):
            check(not can_send, "Replay tried to enable dispatch")
            if not conditional:
                return front.Gate(out, which, case, hashes, False)
            item = archived_gate(out, which, case, hashes, False)
            item.audit = {}
            gates.append(item)
            return item

        bridge = SimpleNamespace(Gate=gate, events_for=front.events_for, FRONT_STAGES=front.FRONT_STAGES,
                                 execute_native=front.execute_native)
        original = full.execute_case
        execute = front.bind(original, {**original.__globals__, "OUT": paths})
        feedback = execute(False, api, bridge, row, draw, state, tax, blocked)
        c = row["case"]
        output, archive = paths / "replay" / draw, ROOT / "live" / draw
        check(io.sha(output / "events" / (c + ".json")) == io.sha(archive / "events" / (c + ".json")), c)
        case_tree = same_tree(output / "peer/cases" / c, archive / "peer/cases" / c)
        if conditional:
            only, = gates
            io.save(paths.dest / "audit" / draw / (c + ".json"), dict(calls=only.audit, peer=case_tree))
        return feedback

    return work


def no_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise Mismatch("Offline recovery attempted network access")


def replay(dest, workers, fixture, conditional=True):
    check(not (dest / "replay").exists(), f"Choose a fresh replay directory instead of overwriting {dest}")
    spec = io.read(ROOT / "FRESH_PROTOCOL.json")
    front, _, tax = full.base.target_inputs.trail_context()
    check(spec["transport"] == io.sha(Path(io.__file__)), "Frozen transport changed")
    check(spec["native"] == io.sha(io.TRAIL / "PROTOCOL.json"), "Frozen native protocol changed")
    paths = Paths(dest)
    work = replay_case(front, paths, conditional)
    if fixture:
        protocol = front.protocol(io.TRAIL)
        row = protocol["cases"][0]
        check(row["case"] == FIXTURE, "Unexpected first GAIA trace")
        api = io.enable_wire(False)
        with full.sealed_labels(api, False):
            work(False, api, front, row, "P", {}, tax, set(protocol["unresolved_hashes"]))
        print("First P trace reproduced byte-for-byte.", flush=True)
        return
    execute = front.bind(full.run, {**full.run.__globals__, "OUT": paths, "execute_case": work})
    execute(False, workers)
    check(io.sha(paths / "replay/LINEAGE.json") == io.sha(ROOT / "live/LINEAGE.json"), "Cross-case lineage")


def physical_receipts(pattern, measured, unmetered, seen_ids):
    counts, totals, digests = Counter(), Counter(), {}
    for journal in sorted(ROOT.glob(pattern)):
        relative = journal.relative_to(ROOT).as_posix()
        record = io.read(journal)
        if not record["receipts"]:
            check(relative in unmetered and len(list(journal.parent.glob("WIRE_RESPONSE_*.json"))) == 0, relative)
            counts["EMPTY_JOURNAL"] += 1
            digests[relative] = dict(journal=io.sha(journal), status="EMPTY_JOURNAL")
            continue
        entry, = record["receipts"]
        check(relative in measured and measured[relative] == (entry["request_hash"], entry["reserved_tokens"]), relative)
        status = entry["status"]
        counts[status] += 1
        check(not entry["dry_run"] and not entry["automatic_retry"] and entry["requested_model"] == "deepseek-flash",
              relative)
        response_digest = entry.get("response_sha256")
        if response_digest and entry.get("wire_response_file"):
            check(io.sha(journal.parent / entry["wire_response_file"]) == response_digest, relative)
        digests[relative] = dict(journal=io.sha(journal), status=status, response=response_digest)
        if status != "COMPLETE":
            check(status in ("UNKNOWN", "IN_FLIGHT", "REJECTED_INPUT_LIMIT"), relative)
            totals["unsettled_reserved_tokens"] += entry["reserved_tokens"]
            continue
        wire = io.read(journal.parent / entry["wire_response_file"])
        identity = io.hash_bytes(wire["id"].encode())
        check(identity not in seen_ids and wire["id"] == entry["response_id"] and entry["http_status"] == 200 and
              wire["model"] == entry["response_model"] == "deepseek-flash", relative)
        check(entry["finished_unix"] >= entry["started_unix"], relative)
        seen_ids.add(identity)
        usage = wire["usage"]
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens",
                     "prompt_cache_miss_tokens"):
            amount = usage.get(name)
            if amount is not None:
                check(amount == entry["usage"][name], (relative, name))
                totals[name] += amount
        check(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], relative)
    return dict(counts=dict(counts), usage=dict(totals)), digests


def seal(dest):
    paths = Paths(dest)
    front, _, _ = full.base.target_inputs.trail_context()
    protocol = front.protocol(io.TRAIL)
    rows = protocol["cases"]
    cases, calls, measured, unmetered, peers = {}, {}, {}, set(), {}
    evidence, eligibility = Counter(), Counter()
    for d in full.DRAWS:
        check({p.stem for p in (paths / "replay" / d / "cases").glob("*.json")} ==
              {row["case"] for row in rows}, d)
        for row in rows:
            c = row["case"]
            name = f"{d}/{c}"
            rel = Path(d) / "cases" / (c + ".json")
            case = io.read(paths / "replay" / rel)
            cases[name] = io.sha(paths / "replay" / rel)
            eligibility[d] += int(case["eligible"])
            recorded = io.read(dest / "audit" / d / (c + ".json"))
            peers[name] = recorded["peer"]
            audit = recorded["calls"]
            for slot, call in audit.items():
                evidence[call["evidence"]] += 1
                if "journal" not in call:
                    continue
                journal = f"native_bank/wires/{d}/{c}/{call['request']}/api.json"
                check(io.sha(ROOT / journal) == call["journal"], (name, slot))
                if call["evidence"] == "historical_unmetered_abort":
                    unmetered.add(journal)
                else:
                    measured[journal] = (call["request"], call["reserve"])
            for stage, call in case["tail"].items():
                if call["status"] == "cap":
                    continue
                journal, = (ROOT / "wire" / d / c / stage / "slot_00").glob("attempt_*/api.json")
                measured[journal.relative_to(ROOT).as_posix()] = (call["request"], call["reserve"])
            calls[name] = dict(native=audit, tail=case["tail"])
    seen_ids = set()
    native, native_files = physical_receipts("native_bank/wires/*/*/*/api.json", measured, unmetered, seen_ids)
    tail, tail_files = physical_receipts("wire/*/*/*/slot_00/attempt_*/api.json", measured, unmetered, seen_ids)
    files = native_files | tail_files
    check(files.keys() == measured.keys() | unmetered, "Every physical journal must be covered exactly by replay")
    original_seal = front.bind(full.seal, {**full.seal.__globals__, "OUT": paths})
    original_seal()
    legacy = io.read(paths / "FRESH_SEALED.json")
    check(legacy["unique_new"] == len(seen_ids) and legacy["usage"]["total_tokens"] ==
          native["usage"]["total_tokens"] + tail["usage"]["total_tokens"], "Physical and frozen seals disagree")
    manifest = dict(protocol=io.sha(ROOT / "FRESH_PROTOCOL.json"), lineage=legacy["online_lineage"],
                    prediction_and_usage_seal=io.sha(paths / "FRESH_SEALED.json"), cases=cases,
                    peer_tree=peers, calls=calls, physical_journals=files, evidence=dict(evidence),
                    eligible=dict(eligibility), native=native, tail=tail, unique_confirmed=len(seen_ids),
                    sealed_with=io.sha(Path(__file__)),
                    limitations="Historical stop and unmetered abort controls supply no independent timing or "
                                "billing proof. Unsettled reservations are capacity bounds; currency needs an invoice.")
    sha = io.save(dest / "RECOVERY_SEAL.json", manifest)
    print("Recovery seal", sha, "evidence", dict(evidence), "eligible", dict(eligibility), flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "seal", "fixture", "original-fixture"))
    parser.add_argument("--dest", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=8)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    with patch.object(socket.socket, "connect_ex", side_effect=Mismatch("Offline recovery attempted network access")):
        if args.action == "seal":
            seal(args.dest.resolve())
        else:
            replay(args.dest.resolve(), args.workers, "fixture" in args.action, args.action != "original-fixture")


if __name__ == "__main__":
    cli()
