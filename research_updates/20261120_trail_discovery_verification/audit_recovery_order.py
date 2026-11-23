"""Inspect the retained pre-send journals and local timing evidence after sealing."""
import argparse
from pathlib import Path
import sys

from recover_fresh import DEFAULT, ROOT, check, full, io, no_network


def audit(dest):
    seal_path = dest / "RECOVERY_SEAL.json"
    seal = io.read(seal_path)
    front, _, _ = full.base.target_inputs.trail_context()
    transport = Path(sys.modules[front.HTTPDiagnosisProvider.__module__].__file__)
    front.protocol(io.TRAIL)
    check(io.read(io.TRAIL / "PROTOCOL.json")["front_code"][transport.name] == io.sha(transport), transport)
    temporary, timed, sibling_empty = {}, {}, set()
    for name, case in seal["calls"].items():
        draw, c = name.split("/")
        sibling = "P" if draw == "O" else "O"
        for slot, audit in case["native"].items():
            kind = audit["evidence"]
            digest, reserve = audit["request"], audit["reserve"]
            recorded = ROOT / "live" / draw / "peer/cases" / c / slot
            if kind == "historical_unmetered_abort":
                check(not (recorded / "CACHE.json").exists() and not (recorded / "RESULT.json").exists(), recorded)
                check(io.read(recorded.parent / "MODEL_COST.json") == dict(calls=1, tokens=0, reserved=0), recorded)
                journal = ROOT / "native_bank/wires" / draw / c / digest / "api.json"
                pending_path = journal.with_suffix(".json.pending")
                final, pending = io.read(journal), io.read(pending_path)
                first, = pending["receipts"]
                check(not final["receipts"] and final["calls"] == 0 and io.sha(journal) == audit["journal"], journal)
                check(first["request_hash"] == digest and first["reserved_tokens"] == reserve and
                      first["status"] == "IN_FLIGHT" and pending["calls"] == first["call_index"] == 1 and
                      pending["used_tokens"] == 0 and pending["unknown_reserved_tokens"] == reserve and
                      not first["dry_run"] and not first["automatic_retry"], pending_path)
                check(not first.keys() & {"http_status", "response_id", "finished_unix", "usage", "response_sha256"} and
                      not list(journal.parent.glob("WIRE_RESPONSE_*.json")), pending_path)
                temporary[(draw, c, digest)] = dict(slot=slot, journal=io.sha(journal), pending=io.sha(pending_path),
                                                    reserve=reserve, started_unix=first["started_unix"])
            if kind == "terminal_cross_draw_stop" and audit["opposite_terminal"] == "EMPTY_JOURNAL":
                sibling_empty.add((sibling, c, digest))
            if kind == "historical_opposite_stop":
                bank = ROOT / "native_bank/wires" / sibling / c / digest / "api.json"
                receipt, = io.read(bank)["receipts"]
                stamp = (recorded / "CACHE.json").stat().st_mtime
                check(io.sha(bank) == audit["opposite_journal"] and receipt["request_hash"] == digest and
                      receipt["status"] == "COMPLETE", bank)
                timed[f"{name}/{slot}"] = dict(request=digest, opposite_started=receipt["started_unix"],
                    opposite_finished=receipt["finished_unix"], stop_file_mtime=stamp,
                    inside=receipt["started_unix"] <= stamp <= receipt["finished_unix"])
    check(temporary.keys() == sibling_empty, "Unmetered aborts and the sibling empty-journal stops differ")
    result = dict(seal=io.sha(seal_path), frozen_transport=io.sha(transport), paired_empty=len(sibling_empty),
                  inside_window=sum(row["inside"] for row in timed.values()), timed=timed,
                  unmetered={"/".join(key): value for key, value in temporary.items()})
    digest = io.save(dest / "ORDER_EVIDENCE.json", result)
    print("Order evidence", digest, "timing windows", result["inside_window"], "of", len(timed),
          "matched pre-send journals", result["paired_empty"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    audit(args.dest.resolve())
