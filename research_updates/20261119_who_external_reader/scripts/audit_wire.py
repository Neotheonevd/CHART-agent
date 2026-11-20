"""Validate every dispatched request and its single completed provider transaction locally."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import external as study


def audit(root):
    predictions = study.read(root / "PREDICTIONS.json")
    assert (root / "REPLAYED.json").read_bytes() == (root / "PREDICTIONS.json").read_bytes()
    seen, ids, starts, ends = set(), set(), [], []
    for cell, records in predictions.items():
        for entry in records:
            case = entry["case"]
            for charge in entry["charges"]:
                key = (cell,case,charge["ordinal"])
                assert key not in seen
                seen.add(key)
                slot = root/"wire"/cell/case/f"slot_{charge['ordinal']:02d}"
                journals = list(slot.glob("attempt_*/api.json"))
                assert len(journals) == 1
                journal = journals[0]
                data = study.read(journal)
                assert not data["blocked_unknown"] and data["unknown_reserved_tokens"] == 0 and data["calls"] == 1
                receipt, = data["receipts"]
                assert receipt["status"] == "COMPLETE" and receipt["http_status"] == 200
                assert receipt["dry_run"] is False and receipt["automatic_retry"] is False
                assert receipt["model"] == receipt["requested_model"] == receipt["response_model"] == study.MODEL
                assert receipt["usage"] == charge["usage"] and receipt["usage"]["total_tokens"] == data["used_tokens"]
                binding = study.read(slot/"BINDING.json")
                assert binding["key"] == receipt["request_hash"] == charge["request"]
                assert binding["reserve"] == receipt["reserved_tokens"] == charge["reserve"]
                raw_file, = slot.glob("attempt_*/WIRE_RESPONSE_*.json")
                assert raw_file == journal.parent/receipt["wire_response_file"]
                assert study.checksum(raw_file.read_bytes()) == receipt["response_sha256"] == charge["response"]
                response = study.read(raw_file)
                assert response["id"] == receipt["response_id"] and response["id"] not in ids
                ids.add(response["id"])
                assert study.checksum(response["id"].encode()) == charge["response_id_sha256"]
                assert response["usage"] == charge["usage"] and response["model"] == study.MODEL
                assert response["choices"][0]["finish_reason"] == charge["finish"]
                assert receipt["started_unix"] <= receipt["finished_unix"]
                starts.append(receipt["started_unix"])
                ends.append(receipt["finished_unix"])
    physical = set()
    for raw in (root/"wire").glob("*/*/slot_*/attempt_*/api.json"):
        cell, case, slot = raw.relative_to(root/"wire").parts[:3]
        physical.add((cell,case,int(slot.split("_")[1])))
    assert seen == physical and len(ids) == len(physical)
    assert len(list((root/"wire").glob("*/*/slot_*/attempt_*/WIRE_RESPONSE_*.json"))) == len(seen)
    return dict(replayed_cases=sum(map(len,predictions.values())), unique_physical=len(physical),
                verified_raw_replies=len(ids), uncertain=0, orphan_replies=0, automatic_retries=0,
                first_dispatch_utc=datetime.fromtimestamp(min(starts),timezone.utc).isoformat(),
                last_receipt_utc=datetime.fromtimestamp(max(ends),timezone.utc).isoformat(),
                predictions_sha256=study.checksum((root/"PREDICTIONS.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,default=study.OUT)
    args=cli.parse_args()
    record=audit(args.work)
    study.write(args.work/"PHYSICAL_AUDIT.json",record)
    print(record)
