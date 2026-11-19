"""Verify both socket-disabled replays and their raw local request/response archives."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inspect_adapter import digest, write


def read(path):
    return json.loads(path.read_bytes())


def verify(kit):
    cases = read(kit / "FORK.json")["cases"]
    report = {}
    for name, projection in (("transport_fixed", "INITIAL_PUBLIC.json"), ("native_fork", "PREDICTIONS.json")):
        saved = read(kit / projection)
        work = kit / name
        for case in cases:
            live = work / "live" / case
            replay = work / "offline" / case
            published = saved[case]
            assert read(replay / "PUBLIC.json") == read(live / "PUBLIC.json") == published
            assert read(replay / "OBSERVER.json") == read(live / "OBSERVER.json")
            if name == "native_fork":
                assert read(live / "REUSE.json") == read(replay / "REUSE.json") == read(kit / "REUSE.json")[case]
            receipt_dir = work / "physical" / case
            assert len(list(receipt_dir.glob("*/STATUS.json"))) == published["calls"]
            for row in published["receipts"]:
                folder = receipt_dir / str(row["call"]).zfill(4)
                assert read(folder / "STATUS.json") == row and row["status"] == "COMPLETE"
                req = (folder / "request.json").read_bytes()
                reply = (folder / "response.json").read_bytes()
                assert hashlib.sha256(req).hexdigest() == row["request_sha256"]
                assert hashlib.sha256(reply).hexdigest() == row["response_sha256"]
                value = json.loads(reply)
                assert value["model"] == json.loads(req)["model"] == "deepseek-flash"
                assert digest(value["id"]) == row["id_hash"]
                assert value["usage"]["total_tokens"] == row["tokens"]
            report.setdefault(name, {})[case] = dict(calls=published["calls"], tokens=published["tokens"],
                observer_sha256=digest(read(live / "OBSERVER.json")), public_sha256=digest(published))
    write(kit / "OFFLINE_REPLAY.json", report)
    print("raw archives and offline criterion records verified", {k: sum(v["calls"] for v in runs.values()) for k, runs in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    verify(parser.parse_args().kit)
