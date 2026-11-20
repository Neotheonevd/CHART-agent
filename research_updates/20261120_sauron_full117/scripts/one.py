"""Run one Sauron task with an append-only, exact-request tape and read-only trace tools."""
import argparse
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import socket
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("CERI_SAURON_FULL_OUT", ROOT / "runs/trail_sauron_full117_20261120_01")).resolve()
PILOT = Path(os.environ.get("CERI_SAURON_PILOT", ROOT / "runs/trail_sauron_adapter_20261119_01")).resolve()
PARENT = Path(os.environ.get("CERI_TRAIL_PARENT", ROOT / "runs/trail_fresh_prefix117_20261119_01/release_download")).resolve()
READER = Path(os.environ.get("CERI_TRAIL_READER", ROOT / "runs/trail_reader_choice117_20261119_01/release_download")).resolve()
TRACES = Path(os.environ.get("CERI_TRAIL_TRACES", ROOT.parent / "ceri-research/inputs/trail_official148_0ffbed9_20261116/benchmarking/data/GAIA")).resolve()
PILOT_SCRIPTS = PILOT / "release_download/scripts" if (PILOT / "release_download/scripts").is_dir() else PILOT / "scripts"
sys.path.insert(0, str(PILOT_SCRIPTS))
import probe
from fork_budget import request_bytes
from inspect_adapter import digest, write


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(case, mode):
    p = read(OUT / "PROTOCOL.json")
    assert case in p["cases"] and sha(HERE / "one.py") == p["full_code"]["one.py"]
    assert sha(PILOT / "SOURCE_TREE.json") == p["source_registry_sha256"]
    assert all(sha(PILOT_SCRIPTS / name) == h for name, h in p["source_code"].items())
    anchor = case in p["pilot_hashes"]
    if mode != "live":
        def refuse(*args, **kwargs):
            raise RuntimeError("Offline replay attempted a connection")
        socket.socket.connect = socket.socket.connect_ex = refuse
    source = PILOT / "native_fork/physical" / case if anchor else OUT / "physical" / case
    if mode == "live" and not anchor:
        source.mkdir(parents=True, exist_ok=True)
    parent = OUT / "attempts" / mode / case
    parent.mkdir(parents=True, exist_ok=True)
    work = parent / ("%03d" % (len(list(parent.iterdir())) + 1))
    work.mkdir()
    old = read(PILOT / "PREDICTIONS.json")[case] if anchor else None
    if old is not None:
        assert digest(old) == p["pilot_hashes"][case]
    expected = old if anchor else read(OUT / "records/live" / (case + ".json")) if mode == "offline" else None
    replay = mode != "live" or anchor
    if replay:
        dest = work / "live" / case / "PUBLIC.json"
        write(dest, expected)
    else:
        from dotenv import dotenv_values
        env = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
        assert (env.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
        assert env.get("DEEPSEEK_MODEL", "deepseek-flash") == "deepseek-flash"
        os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]

    base = probe.Journal

    class PersistentTape(base):
        def __init__(self, folder, limits, _replay):
            super().__init__(source, limits, True)
            self.denied = {item["request_sha256"] for f in source.glob("*/STATUS.json")
                           if (item := read(f)).get("status") != "COMPLETE"}

        def transact(self, request, timeout):
            ordinal = self.calls + 1
            directory = source / ("%04d" % ordinal)
            existing = (directory / "STATUS.json").is_file()
            if directory.is_dir() and not existing:
                raise RuntimeError("Incomplete local request slot without a status record; inspect before continuing")
            self.replay = replay or existing
            raw = request_bytes(request)
            h = hashlib.sha256(raw).hexdigest()
            if not self.replay and h in self.denied:
                raise probe.StopTransport("previously_unresolved")
            try:
                return super().transact(request, timeout)
            except IncompleteRead:
                entry = read(directory / "STATUS.json")
                assert not existing and entry["status"] == "IN_FLIGHT" and h == entry["request_sha256"]
                entry.update(status="UNKNOWN", liability=entry["reserve"], error="IncompleteRead")
                probe.save_atomic(directory / "STATUS.json", json.dumps(entry).encode())
                self.audit.append(entry)
                self.denied.add(h)
                raise probe.StopTransport("UNKNOWN") from None
            except probe.StopTransport:
                if self.audit and self.audit[-1]["status"] != "COMPLETE":
                    self.denied.add(self.audit[-1]["request_sha256"])
                raise

    probe.Journal = PersistentTape
    try:
        probe.run(SimpleNamespace(author=Path(os.environ.get("CERI_SAURON_AUTHOR", PILOT / "author_source")),
                                  registry=PILOT / "SOURCE_TREE.json", parent=PARENT, traces=TRACES, case=case,
                                  work=work, protocol=OUT / "PROTOCOL.json", replay=replay))
    finally:
        probe.Journal = base
    doc = read(work / ("offline" if replay else "live") / case / "PUBLIC.json")
    if replay:
        assert digest(doc) == digest(expected)
    assert len(doc["receipts"]) == doc["calls"]
    write(OUT / "records" / mode / (case + ".json"), doc)
    print(mode, case, doc["status"], doc["calls"], doc["tokens"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("live", "offline", "preflight"))
    cli.add_argument("case")
    a = cli.parse_args()
    run(a.case, a.mode)
