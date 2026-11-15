"""Run the frozen 117-case graph coverage ablation after the active Telecom batch."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic, sleep

import run_trail_role_full as trail
from run_capability_pilot import study
from v28_rsi.additive_io import durable_save, install_io_safety

OUT = study("trail_gaia117_graph_coverage_20261115")
TELECOM = study("tau2_pending_blocker_full114_20261115")


def prepare():
    if (OUT / "QUEUED.json").exists() or (OUT / "STARTED.json").exists():
        raise RuntimeError("Already queued")
    trail.prepare(OUT, preserve_local=True)
    protocol = trail.read(OUT / "PROTOCOL.json")
    for path in (Path(__file__).resolve(), trail.HERE / "v28_rsi/additive_io.py"):
        relative = path.relative_to(trail.HERE.parent).as_posix()
        protocol["code"][relative] = trail.sha(path)
        snapshot = OUT / "code_snapshot" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    protocol["primary_comparison"] = "Graph-directed endpoint reads vs local review, on the same shared local findings."
    durable_save(OUT / "PROTOCOL.json", protocol)


def queue():
    with (OUT / "QUEUED.json").open("x", encoding="utf-8") as marker:
        json.dump({"pid": os.getpid(), "after": TELECOM.name, "max_wait_hours": 8}, marker)
    deadline = monotonic() + 8*3600
    while monotonic() < deadline:
        state = trail.read(trail.SESSION)
        if ((TELECOM / "RESULTS.json").exists() and not state.get("active_paid_run")
                and state.get("no_active_paid_queue")):
            trail.StreamGate = install_io_safety()
            trail.save = durable_save
            trail.execute(OUT)
            return
        sleep(30)
    durable_save(OUT / "QUEUE_TIMEOUT.json", {"reason": "Telecom did not release the API queue within 8 hours"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "queue"))
    {"prepare": prepare, "queue": queue}[parser.parse_args().phase]()
