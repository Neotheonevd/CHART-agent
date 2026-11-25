"""Only used after inference. Grade the same predictions two ways and expose paired case IDs."""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
from execution import load, seal, sha


def score(kit, folder):
    sealed = load(folder / "SEALED.json")
    if sha(folder / "predictions.json") != sealed["predictions"] or sha(folder / "schedule.json") != sealed["schedule"]:
        raise ValueError("Predictions or schedule changed after sealing")
    rows = load(kit / "inputs/cohort.json")
    records = load(folder / "predictions.json")
    if [r["case"] for r in records] != [r["case"] for r in rows]:
        raise ValueError("Predictions are incomplete or in a different order")
    return grade_decisions(kit, folder, rows, {r["case"]:r["decision"] for r in records})


def grade_decisions(kit, folder, rows, predictions):
    folder.mkdir(parents=True, exist_ok=True)
    labels = load(kit / "scoring/labels.json")
    spec = spec_from_file_location("official_who_evaluate", kit / "scoring/evaluate.py")
    official = module_from_spec(spec)
    spec.loader.exec_module(official)
    by_case = {}
    for group in ("Algorithm-Generated", "Hand-Crafted"):
        subset = [r for r in rows if r["group"] == group]
        lines = []
        for r in subset:
            decision = predictions[r["case"]]
            if decision is not None:
                lines.append(f"Prediction for {r['filename']}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
        export = folder / f"OFFICIAL_{group}.txt"
        export.write_bytes("\n".join(lines).encode("utf-8"))
        with redirect_stdout(io.StringIO()):
            parsed = official.read_predictions(str(export))
        for r in subset:
            case = r["case"]
            gold = labels[case]
            structured = predictions[case] or {}
            legacy = parsed.get(r["filename"], {})
            by_case[case] = {}
            for method, agent, step in (("official_text", legacy.get("predicted_agent"), legacy.get("predicted_step")),
                                       ("structured_exact", structured.get("agent"), structured.get("step"))):
                actor = agent == gold["mistake_agent"]
                located = step is not None and str(step) == gold["mistake_step"]
                by_case[case][method] = dict(agent=actor, step=located, joint=actor and located)
    groups = {"all":[r["case"] for r in rows]}
    for row in rows:
        for name in (row["group"], row["phase"]):
            groups.setdefault(name, []).append(row["case"])
    counts = {group:dict(n=len(cases), **{m:{k:sum(by_case[c][m][k] for c in cases)
                          for k in ("agent","step","joint")} for m in ("official_text","structured_exact")})
              for group,cases in groups.items()}
    result = dict(groups=counts, by_case=by_case,
                  scorer_sha256=sha(kit / "scoring/evaluate.py"), predictions_sha256=sha(folder / "predictions.json"))
    seal(folder / "scores.json", result)
    return result


def paired(rows, reference, observed):
    result = {}
    for method in ("official_text", "structured_exact"):
        wins, losses, both, neither = [], [], 0, 0
        for r in rows:
            case = r["case"]
            a, b = [s["by_case"][case][method]["joint"] for s in (reference,observed)]
            if a and b:
                both += 1
            elif a:
                losses.append(case)
            elif b:
                wins.append(case)
            else:
                neither += 1
        result[method] = dict(gained=wins, lost=losses, both_correct=both, both_incorrect=neither)
    return result


def compare_peer(kit, file, folder, step_base):
    raw = file.read_text(encoding="utf-8-sig")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError("Provide a JSON list or JSONL with one case per record")
    keyed = {}
    for obj in rows:
        case = obj["case"]
        item = obj.get("decision",obj)
        if case in keyed:
            raise ValueError(f"Duplicate case: {case}")
        if item is None or (item.get("agent") is None and item.get("step") is None):
            keyed[case] = None
            continue
        step = item["step"]
        if not isinstance(item["agent"],str) or not item["agent"].strip() or not (
                type(step) is int or (isinstance(step,str) and step.isdecimal())) or int(step) < step_base:
            raise ValueError(f"Invalid agent or step: {case}")
        keyed[case] = dict(agent=item["agent"],step=int(step)-step_base)
    cohort = load(kit / "inputs/cohort.json")
    if set(keyed) != {r["case"] for r in cohort}:
        raise ValueError("All 184 case IDs must be present, including explicit null predictions")
    folder.mkdir(parents=True, exist_ok=True)
    seal(folder / "predictions.json", [dict(case=r["case"], decision=keyed[r["case"]]) for r in cohort])
    score = grade_decisions(kit, folder, cohort, keyed)
    ref = load(kit / "expected/scores.json")
    seal(folder / "paired.json", paired(cohort, ref, score))
    return score


def terminal_ablation(kit, folder):
    """Replay the same ledger once with only the terminal-rejection registration removed."""
    import sys
    sys.path.insert(0, str(kit / "source/corex-rsi/scripts"))
    import deploy_who_terminal_rejection as deployed
    full = score(kit, folder)
    protocol = load(kit / "inputs/protocol.json")
    rows, publics = load(kit / "inputs/cohort.json"), load(kit / "inputs/public.json")
    def no_exchange(*args):
        raise RuntimeError("Ablation attempted a new model call")
    base, schedule = deployed.study.a.execute("online", rows, publics, lambda _:no_exchange,
                                                folder, protocol["phases"], work_identity=protocol["work_identity"])
    if schedule != load(folder / "schedule.json"):
        raise ValueError("Ablation changed the frozen schedule")
    records = load(folder / "predictions.json")
    if any(base[r["case"]]["charges"] != r["charges"] for r in records):
        raise ValueError("Ablation changed the model calls")
    out = folder / "without_terminal_rejection"
    out.mkdir(exist_ok=True)
    decisions = {r["case"]:base[r["case"]]["decision"] for r in rows}
    seal(out / "predictions.json", [dict(case=r["case"],decision=decisions[r["case"]]) for r in rows])
    result = grade_decisions(kit, out, rows, decisions)
    seal(out / "full_vs_without.json", dict(paired=paired(rows,result,full),
         changed_cases=[r["case"] for r in records if r["decision"] != decisions[r["case"]]],
         n=len(records), same_case_ledgers=True, new_calls=0))
    return result
