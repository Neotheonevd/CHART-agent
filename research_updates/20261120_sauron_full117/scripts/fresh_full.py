"""Repeat the registered Sauron comparison with 117 independently sampled traces in a new directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main(args):
    work, release = args.work.resolve(), args.release.resolve()
    inputs = [release, args.pilot.resolve(), args.parent.resolve(), args.reader.resolve(), args.author.resolve(), args.traces.resolve()]
    if any(work == source or work.is_relative_to(source) for source in inputs):
        raise ValueError("Choose a separate output directory")
    if os.name == "nt":
        # Sauron nests its checkpoint and evidence names inside the caller's run directory.
        absolute = str(work)
        if not absolute.startswith("\\\\?\\"):
            absolute = "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
            work = Path(absolute)
    os.environ.update(CERI_SAURON_FULL_OUT=str(work), CERI_SAURON_PILOT=str(args.pilot.resolve()),
                      CERI_TRAIL_PARENT=str(args.parent.resolve()), CERI_TRAIL_READER=str(args.reader.resolve()),
                      CERI_TRAIL_TRACES=str(args.traces.resolve()), CERI_SAURON_AUTHOR=str(args.author.resolve()))
    sys.path.insert(0, str(HERE))
    import one
    spec = one.read(release / "PROTOCOL.json")
    source = release / "PROTOCOL.json"
    frozen = one.read(release / "FROZEN.json")
    assert one.sha(source) == frozen[source.name] and len(set(spec["cases"])) == 117
    assert all(one.sha(HERE / name) == digest for name, digest in spec["full_code"].items())
    assert one.sha(one.PILOT_SCRIPTS / "fork_budget.py") == spec["helper_sha256"]
    if args.stage == "run" and (not args.config_dir or not (args.config_dir / ".env").is_file()):
        raise ValueError("Provide --config-dir pointing to the directory containing your local DeepSeek .env")
    if args.config_dir:
        one.ROOT = args.config_dir.resolve()
    selected = args.worker_case or args.case
    if selected and (args.stage == "grade" or selected not in spec["cases"]):
        raise ValueError("Grading uses all 117 registered cases; sampling accepts only registered IDs")

    # The published run reused exactly two pilot tapes. A new run must sample these two as well.
    if not args.worker_case:
        one.write(work / "PROTOCOL.json", {**spec, "pilot_hashes": {}})
        one.write(work / "SAMPLE_SOURCE.json", dict(protocol=one.sha(source), fresh_cases=117,
                  formerly_pilot=sorted(spec["pilot_hashes"]), compare_to_reader=spec["pinned_reader_predictions"]))
    if one.read(work / "PROTOCOL.json") != {**spec, "pilot_hashes": {}}:
        raise ValueError("The work directory has another sampling protocol")

    if args.stage in ("run", "replay"):
        mode = "live" if args.stage == "run" else "offline"
        if args.worker_case:
            if not (work / "records" / mode / (args.worker_case + ".json")).is_file():
                one.run(args.worker_case, mode)
            return
        def child(case):
            command = [sys.executable, "-s", "-P", "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker-case", case]
            env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH="", PYTHONUTF8="1")
            subprocess.run(command, check=True, env=env)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(child, [args.case] if args.case else spec["cases"]))
        return

    if not args.labels or not args.scorer:
        raise ValueError("Grading requires --labels and --scorer pointing to the official scoring inputs")
    from score_full import analyze, audit_raw
    assert one.sha(release / "PREDICTIONS.json") == frozen["PREDICTIONS.json"]
    old = {r["id_hash"] for doc in one.read(release / "PREDICTIONS.json").values() for r in doc["receipts"] if r["status"] == "COMPLETE"}
    docs, used = {}, set()
    for case in spec["cases"]:
        doc = one.read(work / "records/live" / (case + ".json"))
        assert case == doc["case"] and doc == one.read(work / "records/offline" / (case + ".json"))
        audit_raw(case, doc, work / "physical" / case, old)
        identities = [r["id_hash"] for r in doc["receipts"] if r["status"] == "COMPLETE"]
        assert len(set(identities)) == len(identities) and not used.intersection(identities)
        used.update(identities)
        docs[case] = doc
    kit = work / "scored"
    kit.mkdir(exist_ok=True)
    for name in ("PROTOCOL.json", "PREFLIGHT.json"):
        if not (kit / name).exists():
            shutil.copyfile(release / name, kit / name)
        assert one.sha(kit / name) == frozen[name]
    one.write(kit / "PREDICTIONS.json", docs)
    one.write(kit / "FROZEN.json", {n: one.sha(kit / n) for n in ("PREDICTIONS.json", "PREFLIGHT.json", "PROTOCOL.json")})
    analyze(kit, one.PARENT, one.READER, one.TRACES, args.labels, args.scorer, True)
    print("Verified independent new responses:", len(used), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "replay", "grade"))
    cli.add_argument("--release", type=Path, default=HERE.parent)
    for field in ("pilot", "parent", "reader", "traces", "author", "work"):
        cli.add_argument("--" + field, type=Path, required=True)
    for field in ("config-dir", "labels", "scorer"):
        cli.add_argument("--" + field, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    cli.add_argument("--case")
    cli.add_argument("--worker-case", help=argparse.SUPPRESS)
    main(cli.parse_args())
