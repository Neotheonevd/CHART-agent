"""Run the full fixed-budget benchmark after the blocker-rescue pair."""

import argparse
from pathlib import Path
import shutil

import run_tau2_persistent_full as full
from v28_rsi import tau2_pending_blockers as actor

live = full.live
PAIR = full.STUDIES / "tau2_pending_blocker_pair_20261115"
OUT = full.STUDIES / "tau2_pending_blocker_full114_20261115"


def gate():
    result = live.read(PAIR / "RESULTS.json")
    if result["n_paired_scored"] != 2 or result["net"] <= 0:
        raise RuntimeError("The matched pre-handoff comparison did not establish a repair gain")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    phase = parser.parse_args().phase
    full.OUT = OUT
    full.actor = actor
    full.prerequisites = gate
    if phase == "run":
        full.run()
        return
    full.prepare()
    protocol = live.read(OUT / "PROTOCOL.json")
    for path in (Path(__file__), Path(full.__file__), PAIR / "PROTOCOL.json", PAIR / "RESULTS.json",
                 live.HERE / "v28_rsi/tau2_persistent_repair.py"):
        digest = live.sha(path)
        protocol["pins"][str(path.resolve())] = digest
        if path.suffix == ".py":
            shutil.copy2(path, OUT / "SOURCE_SNAPSHOT" / f"{digest[:12]}_{path.name}")
    protocol["scope"] = "114 original Telecom tasks. All arms retain confirmed blockers before handoff."
    live.durable_save(OUT / "PROTOCOL.json", protocol)


if __name__ == "__main__":
    main()
