"""Compare the portable two-trace scores against the pinned official TRAIL scoring functions."""
import argparse
import ast
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grade_pilot import geometry, method_pairs, read, sha
from inspect_adapter import write

SCORER_BLOB = "4289a1b192996b9c7fe4573db1ae27d5f78a7047"


def scoring_function(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    options = (raw, raw.rstrip(b"\n") + b"\n")
    source = next(s for s in options if hashlib.sha1(b"blob " + str(len(s)).encode() + b"\0" + s).hexdigest() == SCORER_BLOB)
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in ("normalize_category", "calculate_metrics")]
    assert len(functions) == 2
    scope = dict(np=np, Dict=Dict, List=List)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope["calculate_metrics"]


def verify(args):
    sys.path.insert(0, str(args.parent / "scripts"))
    import front
    from evaluate import label_at
    from location_protocol import mapped_pairs

    for kit in (args.kit, args.reader):
        assert all(sha(kit / name) == value for name, value in read(kit / "FROZEN.json").items())
    labels = read(args.parent / "SCORING_INPUTS.json")
    assert labels["official_scorer_blob"] == SCORER_BLOB
    official = scoring_function(args.scorer)
    score = read(args.kit / "SCORES.json")
    small = read(args.kit / "INITIAL_PUBLIC.json")
    native = read(args.kit / "PREDICTIONS.json")
    ceri = read(args.reader / "PREDICTIONS.json")
    index = {r["case"]: r for r in front.protocol(args.parent)["cases"]}
    methods = defaultdict(list)
    for case in read(args.kit / "FORK.json")["cases"]:
        raw_gold, _ = label_at(args.labels, case, labels)
        events = front.events_for(args.traces, index[case])
        geom = geometry(events)
        _, predictions = method_pairs(case, small[case], native[case], ceri)
        for method, pairs in predictions.items():
            for view, coords in (("native", pairs), ("mapped", mapped_pairs(pairs, geom, events)[0])):
                predicted = {"errors": [{"location": loc, "category": cat} for loc, cat in coords]}
                calculated = official(raw_gold, predicted, labels["categories"])
                stored = score["cases"][case]["cases"][view][method]
                for key, reference in (("joint", "joint_accuracy"), ("location", "location_accuracy")):
                    assert math.isclose(stored[key], calculated[reference], abs_tol=1e-12)
                methods[view, method].append(calculated)
    for (view, method), rows in methods.items():
        expected = score["summary"][view][method]
        for key, reference in (("location_category_joint", "joint_accuracy"), ("location_accuracy", "location_accuracy")):
            assert math.isclose(expected[key], np.mean([row[reference] for row in rows]), abs_tol=1e-12)
        weighted = f1_score([row["y_true"] for row in rows], [row["y_pred"] for row in rows], average="weighted", zero_division=0)
        assert math.isclose(expected["weighted_category_f1"], weighted, abs_tol=1e-12)
    report = dict(per_case_records=sum(map(len, methods.values())), aggregate_records=len(methods), source_blob=SCORER_BLOB,
                  scores_sha256=sha(args.kit / "SCORES.json"), labels_manifest_sha256=sha(args.parent / "SCORING_INPUTS.json"))
    if args.write:
        write(args.kit / "OFFICIAL_CHECK.json", report)
    assert read(args.kit / "OFFICIAL_CHECK.json") == report
    print("official reference verified", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=HERE.parent)
    for value in ("parent", "reader", "traces", "labels", "scorer"):
        parser.add_argument("--" + value, required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    verify(parser.parse_args())
