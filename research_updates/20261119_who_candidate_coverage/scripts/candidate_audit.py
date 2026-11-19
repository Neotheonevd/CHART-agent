"""Recover the alternatives actually proposed by the previous answer-hidden Who runs."""
import hashlib
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "runs/who_seed_contest184_20261119_01"
KIT = ROOT / "runs/who_reproduction_20261119_01/from_github"
OUT = ROOT / "runs/who_unexplained184_20261119_01"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing result differs: {path}")
        return
    temp = path.with_suffix(".pending")
    temp.write_bytes(data)
    temp.replace(path)


def collect():
    manifest = read(PRIOR / "PROTOCOL.json")
    public_file = PRIOR / "no_task_answer/inputs/public.json"
    assert sha(public_file) == manifest["masked_public_sha256"]
    public = read(public_file)
    assert len(public) == 184 and not any(p["reference_task_answer"] for p in public.values())
    result = {}
    for cell in ("A_control", "C_control", "D_control"):
        folder = PRIOR / cell
        assert sha(folder / "COORDINATES.json") == read(folder / "FINISHED.json")["coordinates"]
        rows = {r["case"]: r for r in read(folder / "COORDINATES.json")}
        result[cell] = {}
        for phase in ("calibration", "evaluation"):
            path = folder / "reference" / (phase + ".sqlite")
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as ledger:
                for case, row in rows.items():
                    if row["phase"] != phase:
                        continue
                    charges = row["charges"]
                    before = next((i for i, q in enumerate(charges) if q["stage"] == "before"), None)
                    alt, raw_step, status = None, None, "unscheduled"
                    if before is not None:
                        raw, checksum, key = ledger.execute(
                            "select raw,checksum,key from slots where case_key=? and ordinal=? and stage='before' and status='complete'",
                            (case, before)).fetchone()
                        assert hashlib.sha256(raw).hexdigest() == checksum == charges[before]["response"]
                        assert key == charges[before]["request"]
                        content = json.loads(raw)["choices"][0]["message"]["content"]
                        try:
                            obj = json.loads(content)
                        except ValueError:
                            obj = {}
                        raw_step = obj.get("alternative_step") if isinstance(obj, dict) else None
                        h = public[case]["history"]
                        status = "no_registered_alternative"
                        if type(raw_step) is int and 0 <= raw_step < len(h):
                            e = h[raw_step]
                            alt = dict(agent=e.get("name") or e.get("role"), step=raw_step)
                            status = "same_step" if row["seed"] and raw_step == row["seed"]["step"] else "nominated"
                    result[cell][case] = dict(phase=phase, group=row["group"], seed=row["seed"], alternative=alt,
                        status=status, final=row["final"], adjudication_invoked=any(q["stage"]=="after" for q in charges),
                        before_response=charges[before]["response"] if before is not None else None)
    save(OUT / "HISTORICAL_CANDIDATES.json", result)
    return result


def score_candidates(result):
    # Import the fixed upstream text parser strictly after observable nominations were saved.
    import sys
    from tempfile import TemporaryDirectory
    sys.path.insert(0, str(KIT))
    from grading import grade_decisions
    rows = read(KIT / "inputs/cohort.json")
    summary = {}
    with TemporaryDirectory(dir=OUT) as temp:
        for cell, cases in result.items():
            arms = {}
            for key in ("seed", "alternative", "final"):
                dest = Path(temp) / cell / key
                predictions = {c: row[key] for c, row in cases.items()}
                save(dest / "predictions.json", [dict(case=r["case"], decision=predictions[r["case"]]) for r in rows])
                grades = grade_decisions(KIT, dest, rows, predictions)
                arms[key] = {c: r["official_text"]["joint"] for c, r in grades["by_case"].items()}
            summary[cell] = {}
            for name in ("all", "calibration", "evaluation", "Algorithm-Generated", "Hand-Crafted"):
                ids = [c for c,r in cases.items() if name=="all" or name in (r["phase"],r["group"])]
                seed, alt, final = [{c for c in ids if arms[k][c]} for k in ("seed","alternative","final")]
                wrong = set(ids)-final
                summary[cell][name] = dict(n=len(ids), seed_correct=len(seed), final_correct=len(final),
                    proposed_alternative=sum(cases[c]["status"]=="nominated" for c in ids),
                    either_candidate_correct=len(seed|alt), alt_only=len(alt-seed), seed_only=len(seed-alt),
                    selected_alt_only=len((alt-seed)&final), final_outside_pair=len(final-(seed|alt)),
                    failures_with_correct_candidate=len(wrong&(seed|alt)), failures_with_neither=len(wrong-(seed|alt)),
                    failures_without_review_slot=sum(cases[c]["status"]=="unscheduled" for c in wrong-(seed|alt)))
    save(OUT / "HISTORICAL_COVERAGE.json", dict(source=sha(OUT / "HISTORICAL_CANDIDATES.json"), cells=summary))
    for c,groups in summary.items():
        print(c, "calibration", groups["calibration"], "all", groups["all"])


if __name__=="__main__":
    score_candidates(collect())
