"""Rebuild Who&When decisions using archived or fresh provider replies; report both scoring conventions."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))
sys.dont_write_bytecode = True
from execution import load, run, seal, sha
from grading import compare_peer, paired, score, terminal_ablation


@contextmanager
def standalone_replay(folder, evidence):
    allowed = [KIT, folder, evidence, Path(sys.base_prefix).resolve(), Path(sys.exec_prefix).resolve()]
    active = [True]
    def guard(event, args):
        if not active[0]:
            return
        if event in {"socket.connect","socket.getaddrinfo"}:
            raise PermissionError("Offline replay attempted a network connection")
        if event == "open" and isinstance(args[0], (str,bytes,os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            if not any(p.is_relative_to(root) for root in allowed):
                raise PermissionError(f"Unexpected external file during standalone replay: {p}")
    sys.addaudithook(guard)
    try:
        yield
    finally:
        active[0] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for command in ("replay", "live", "score", "compare", "ablate"):
        sub = commands.add_parser(command)
        sub.add_argument("--out", type=Path, required=command in {"score","ablate"},
                         default=KIT / "output" / ("peer" if command == "compare" else command))
        if command == "replay":
            sub.add_argument("--evidence", type=Path, default=KIT, help="An extracted response package for this same protocol")
        if command == "compare":
            sub.add_argument("predictions", type=Path)
            sub.add_argument("--step-base", type=int, choices=(0,1), default=0)
    args = parser.parse_args()
    pins = load(KIT / "CHECKSUMS.json")
    def verify_material(check):
        for name, digest in pins.items():
            if check(name) and sha(KIT / name) != digest:
                raise ValueError(f"Package file has changed: {name}")
    verify_material(lambda name: name.startswith(("source/", "inputs/")) or name.endswith(".py") and "/" not in name)
    folder = args.out.resolve()
    if folder == KIT or any(folder.is_relative_to(KIT / p) for p in ("inputs","source","expected","historical","scoring")):
        parser.error("Choose a separate output directory")
    # This historical library has a source-location override. Pin it to the distributed code.
    os.environ["CERI_ARCHIVE_ROOT"] = str(KIT / "source/ceri-research")
    if args.mode == "compare":
        verify_material(lambda name: name.startswith(("scoring/", "expected/")))
        result = compare_peer(KIT, args.predictions, folder, args.step_base)
    elif args.mode == "ablate":
        verify_material(lambda name: name.startswith("scoring/"))
        result = terminal_ablation(KIT, folder)
    else:
        if args.mode == "replay":
            evidence = args.evidence.resolve()
            if evidence == KIT:
                verify_material(lambda name: name.startswith("historical/"))
            else:
                for name, digest in load(evidence / "CHECKSUMS.json").items():
                    if sha(evidence / name) != digest:
                        raise ValueError(f"Response package file has changed: {name}")
            with standalone_replay(folder, evidence):
                run(KIT, KIT / "source/corex-rsi", folder, "replay", evidence)
            expected = load(evidence / "expected/archive.json")
            records = load(folder / "predictions.json")
            for r in records:
                ref = expected[r["case"]]
                if r["decision"] != ref["decision"] or r["charges"] != ref["charges"]:
                    raise ValueError(f"Replay disagrees with the archive for {r['case']}")
            print("Exact match for all 184 decisions and per-case request ledgers.", flush=True)
        elif args.mode == "live":
            run(KIT, KIT / "source/corex-rsi", folder, "live")
        verify_material(lambda name: name.startswith(("scoring/", "expected/")))
        result = score(KIT, folder)
        ref = KIT / "expected/scores.json"
        if ref.exists():
            seal(folder / "paired.json", paired(load(KIT / "inputs/cohort.json"), load(ref), result))
    totals = result["groups"]["all"]
    print(f"Official-text joint {totals['official_text']['joint']}/{totals['n']}; "
          f"structured-exact joint {totals['structured_exact']['joint']}/{totals['n']}.")


if __name__ == "__main__":
    main()
