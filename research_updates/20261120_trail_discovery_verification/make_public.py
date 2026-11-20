"""Export numeric event positions and normalized verdicts. No text, wire replies or provider identifiers."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_study as run
from run_study import io


def export():
    spec = run.registered()
    sealed = io.read(run.OUT / "SEALED.json")
    prefix = io.read(run.TRANSFER / "TARGET_PREFIXES.json")["trail"]
    tax = run.target_inputs.trail_context()[2]
    cats = tax["categories"]
    index = {}
    for c, entry in spec["sample"].items():
        trace = run.target_inputs.trace_for("trail", c)
        pos = {e["identifier"]: i for i,e in enumerate(trace.events)}
        def encode(items):
            return [[pos[loc],cats.index(label)] for loc,label in items]
        draws = {}
        for d in ("M","N"):
            src = prefix[d][c]
            case = io.read(run.OUT/"live"/d/(c+".json"))
            commits = {k:v["meter"]["request"] for k,v in {**case["discovery"],**case["verification"]}.items()}
            check = {}
            for arm,v in case["verification"].items():
                verdicts = v["response"]
                for finding in verdicts:
                    assert set(finding) == {"offer","action","kind","old","at","effect","before","related"}
                    for key in ("at","effect","before"):
                        ref = finding[key]
                        assert ref is None or (len(ref) == 4 and all(type(x) is int for x in ref[:3])
                                               and len(ref[3]) == 64 and int(ref[3],16) >= 0)
                check[arm] = dict(verdicts=verdicts, decision_hash=io.key(v["value"]), applied=v["accepted"])
            draws[d] = dict(floor=encode(src["default"]), extra=encode(src["expert"]),
                discoveries={r:encode(val["response"]) for r,val in case["discovery"].items()},
                request_hashes=commits, review=check, selected=case["selected"],
                remaining_after_five=run.old.CAP - sum(m["debit"] for m in src["meters"]))
        index[entry["raw_blob"]] = dict(source_hash=entry["sources"], draws=draws)
    assert len(index)==117 and sealed["counts"]["complete"]==sum(
        len(v["request_hashes"]) for row in index.values() for v in row["draws"].values())
    io.save(run.OUT/"PUBLIC_PATHS.json", index)
    print("Exported original event coordinates and normalized adjudications for",len(index),"traces.")


if __name__ == "__main__":
    export()
