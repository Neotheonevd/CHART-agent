"""Replay normal Retail entry points into an empty directory, using read-only model receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retail_trial import ARMS, GROUPS, OUT, arm_name, initialize, native, plan, store
from native_recheck import offline_runtime


def replay(group):
    p = plan()
    expected = store.read(OUT / "EPISODES_SEALED.json")[group]
    rows = {}
    raw_bank = native.retail_bank.Bank

    class SavedResponses(raw_bank):
        def __init__(self, root, *args):
            super().__init__(OUT, *args)
            assert self.replay

    with offline_runtime(), TemporaryDirectory(dir=OUT) as working, patch.object(native.retail_bank, "Bank", SavedResponses):
        initialize(group, True)
        native.OUT = Path(working)
        for task in p["cases"][group]:
            for mode in ARMS:
                a = arm_name(mode)
                frozen = expected["cases"][task + "/" + mode]
                original = OUT / group / "cases" / task / a
                if frozen["file"] != "RESULT.json":
                    assert store.sha(original / frozen["file"]) == frozen["sha256"]
                    rows[task + "/" + mode] = frozen
                    continue
                native.episode(native.TASKS[task], a, native.OUT)
                recovered = native.OUT / group / "cases" / task / a
                for name in ("MESSAGES", "ACTIONS", "CALLS", "GRADE", "RESULT"):
                    assert store.sha(recovered / (name + ".json")) == store.sha(original / (name + ".json")), (group, task, mode, name)
                rows[task + "/" + mode] = {"file": "RESULT.json", "sha256": store.sha(recovered / "RESULT.json")}
    evidence = dict(protocol=store.sha(OUT / "PROTOCOL.json"), cases=rows)
    assert evidence == expected
    store.save(OUT / "independent_native" / (group + ".json"), evidence)
    print("empty-directory native replay", group, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=list(GROUPS))
    a = cli.parse_args()
    if a.group:
        replay(a.group)
    else:
        def one(group):
            destination = OUT / "independent_native"
            destination.mkdir(exist_ok=True)
            with (destination / (group + ".log")).open("w", encoding="utf8") as log:
                rc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-u", str(__file__), "--group", group],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError("Independent native audit stopped in " + group)
            print(group, "verified", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, GROUPS))
