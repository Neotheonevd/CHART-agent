"""Run and score the two fresh cohorts from the published protocol in a caller-owned directory."""
import argparse
import json
import os
from pathlib import Path
import sys


def main(args):
    release, parent, work = (path.resolve() for path in (args.release, args.parent, args.work))
    if work in (release, parent) or work.is_relative_to(release) or work.is_relative_to(parent):
        raise ValueError("Please choose an independent output directory")
    os.environ.update(CERI_RETAIL_PARENT_SCRIPTS=str(parent / "scripts"), CERI_RETAIL_PARENT=str(parent),
                      COREX_RETAIL_SCOPE_OUT=str(parent), COREX_RETAIL_INPUT=str(args.inputs.resolve()),
                      CERI_RETAIL_ADDRESS_OUT=str(work), COREX_RETAIL_OUT=str(work))
    if args.settings:
        os.environ["COREX_ENV_FILE"] = str(args.settings.resolve())
    sys.path[:0] = [str(release / "scripts"), str(parent / "scripts")]
    from retail_trial import ARMS, arm_name, execute, native, plan, store
    receipt = store.read(release / "REGISTRATION.json")
    work.mkdir(parents=True, exist_ok=True)
    for name in ("PROTOCOL.json", "PROTOCOL_FROZEN.json"):
        store.save(work / name, store.read(release / name))
    registration = work / "GITHUB_protocol.json"
    if registration.exists():
        if store.read(registration) != receipt:
            raise ValueError("The saved registration belongs to a different protocol")
    else:
        store.save(registration, receipt)
    full = plan(check_remote=True)
    groups = ("fresh_validation", "fresh_test")
    if args.stage == "run":
        if not args.settings:
            raise ValueError("Supply --settings with your local DeepSeek model configuration to run a new sample")
        native.retail_bank.setup_db(work)
        for g in groups:
            execute(g, False, args.workers)
    else:
        manifests = {g: store.read(work / g / "SEALED.json") for g in groups}
        seal = work / "EPISODES_SEALED.json"
        if seal.exists():
            existing = store.read(seal)
            for group, manifest in manifests.items():
                if existing.get(group) != manifest:
                    raise ValueError(f"The saved episode manifest differs for {group}")
        else:
            store.save(seal, manifests)
        if args.stage == "replay":
            import subprocess
            for g in groups:
                subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(release / "scripts/native_audit.py"), "--group", g], check=True)
        out = {}
        for group in groups:
            out[group] = {}
            for mode in ARMS:
                solved = scored = 0
                for case in full["cases"][group]:
                    record = manifests[group]["cases"][case + "/" + mode]
                    loc = work / group / "cases" / case / arm_name(mode) / record["file"]
                    assert store.sha(loc) == record["sha256"]
                    if record["file"] == "RESULT.json":
                        result = store.read(loc)
                        assert result["success"] == (abs(result["score"] - 1) <= 1e-6)
                        scored += 1
                        solved += result["success"]
                out[group][mode] = dict(scheduled=len(full["cases"][group]), scored=scored, successes=solved)
        store.save(work / "FRESH_NATIVE_SCORES.json", out)
        print(json.dumps(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "replay", "score"))
    cli.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[1])
    for flag in ("parent", "inputs", "work"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--settings", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    main(cli.parse_args())
