"""Build the numerical evidence pack and official scores from an independent full GAIA run."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trial
from trial import digest, read, save, sha


def build(a):
    kit, dest, work = a.release.resolve(), a.output.resolve(), a.work.resolve()
    if dest in (kit, work) or dest.is_relative_to(kit):
        raise ValueError("Choose a separate directory for the scores of this run")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("PROTOCOL.json", "PRIOR_RECEIPT_IDS.json", "PREFLIGHT.json", "scripts/trial.py", "scripts/binding.py", "scripts/checks.py"):
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            shutil.copyfile(kit / name, path)
        assert sha(path) == sha(kit / name)
    p, base, _, _ = trial.setup(dest, a.parent, a.reader)
    prior = set(read(dest / "PRIOR_RECEIPT_IDS.json"))
    assert read(work / "RUN_SPEC.json") == dict(protocol=sha(dest / "PROTOCOL.json"), cases=p["cases"], draws=p["draws"])
    area = work / a.mode
    predictions, evidence, receipts, lineage = {}, {}, {}, []
    seen, totals = set(), Counter()
    for draw in p["draws"]:
        pp, ee, rr = {}, {}, {}
        assert {f.stem for f in (area / "records" / draw).glob("*.json")} == set(p["cases"])
        for row in base["cases"]:
            c = row["case"]
            rec = read(area / "records" / draw / (c + ".json"))
            assert (rec["case"], rec["draw"]) == (c, draw) and set(rec["predictions"]) == trial.NAMES
            pp[c], rr[c] = rec["predictions"], rec["meters"]
            ee[c] = {k: rec[k] for k in ("shared", "details", "feedback")}
            assert set(rr[c]) == {h for arm in rec["details"].values() for h in arm["calls"]}
            basepath = work / "wires" / draw / c
            present = {f.parent.name for f in basepath.glob("*/api.json")}
            assert present <= set(rr[c])
            for h, meter in rr[c].items():
                if h not in present:
                    assert meter["status"] in ("OVER_ARM_BUDGET", "PREVIOUSLY_UNRESOLVED")
                    continue
                _, raw = trial.front.inspect_receipt(basepath / h, h, meter["reserve"])
                assert meter == dict(hash=h, reserve=meter["reserve"], **raw)
                totals[meter["status"]] += 1
                if meter["status"] == "COMPLETE":
                    identity = meter["id_hash"]
                    assert identity not in prior and identity not in seen
                    seen.add(identity)
                    totals["tokens"] += meter["tokens"]
        predictions[draw], receipts[draw], evidence[draw] = pp, rr, ee
        lineage.extend(read(area / (draw + "_LINEAGE.json")))
    docs = {"PREDICTIONS.json": predictions, "RECEIPTS.json": receipts, "EVIDENCE.json": trial.previous.previous.encode(evidence), "LINEAGE.json": lineage}
    for n, v in docs.items():
        save(dest / n, v)
    save(dest / "FROZEN.json", {n: sha(dest / n) for n in (*docs, "PROTOCOL.json", "PREFLIGHT.json", "PRIOR_RECEIPT_IDS.json")})
    # Restore this script's directory ahead of the two predecessor packages, which also ship a verifier.
    sys.path.insert(0, str(HERE))
    from verify import check
    from evaluate_value import score
    check(dest, a.parent, a.reader, a.traces, True)
    args = SimpleNamespace(kit=dest, parent=a.parent, reader=a.reader, traces=a.traces, labels=a.labels, scorer=a.scorer, write=True)
    score(args)
    if a.scorer:
        from official import verify
        verify(args)
    print("graded independent draws", p["draws"], "distinct valid provider replies", len(seen), totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path, default=HERE.parent)
    cli.add_argument("--mode", choices=("live", "offline"), default="live")
    for name in ("work", "output", "parent", "reader", "traces", "labels"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--scorer", type=Path)
    build(cli.parse_args())
