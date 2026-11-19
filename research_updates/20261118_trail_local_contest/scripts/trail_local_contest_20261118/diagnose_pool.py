"""Which upstream stage could have supplied a missed correct pair? Sixteen exposed pilot cases only."""

from collections import Counter
import json

import inventory
from run_trial import RUNS, PARENT, RESEARCH, RT, load, save, sha


OUT = RUNS["pilot"]
DIAG = OUT/"pool_diagnosis"


def candidates():
    preview = load(inventory.PREVIEW/"PREVIEW.json")
    rows = {v["case"]:v for v in preview["cases"]}
    manifest = {v["case"]:v for v in load(inventory.OUT/"MANIFEST.json")["cases"]}
    cohort = {r["case"]:r for r in load(PARENT/"COHORT.json")}
    output = []
    for case in preview["pilot_cases"]:
        path = inventory.PREVIEW/rows[case]["file"]
        assert sha(path) == manifest[case]["request_sha256"]
        data = json.loads(load(path)["messages"][1]["content"])
        floor = {(e["location"],e["category"]) for e in data["draft"]}
        experts = {(e["location"],e["category"]) for e in data["expert_candidates"]} - floor
        contests = inventory.contests(data)
        linked_pairs = {tuple(c["challenger"]) for c in contests}
        selected = manifest[case]["selected"]
        assert len(contests) == manifest[case]["eligible"]
        archived = load(PARENT/cohort[case]["file"])
        output.append(dict(case=case, floor=sorted(floor), all_experts=sorted(experts),
                           all_eligible_rivals=sorted(linked_pairs), selected=[selected["challenger"]] if selected else [],
                           reader_locations=sorted({e["span"] for e in data["reader_evidence"]}),
                           observed_locations=sorted({e["span_id"] for e in archived})))
    return output


def freeze():
    material = candidates()
    DIAG.mkdir(parents=True,exist_ok=True)
    p = DIAG/"SOURCE_CANDIDATES.json"
    if p.exists():
        assert load(p) == material
    else:
        save(p,material)
    save(DIAG/"PLAN.json",dict(source_sha256=sha(p), runner_sha256=sha(__file__),
         input_includes_labels=False, n=16, scope="Post hoc on the fixed pilot after the main result. Preserve each original floor and count missing official location-category pairs reachable by four nested pools: the selected rival; all rivals admitted by the same reader/edge/category match; all independent expert proposals; any category at a span actually read. Also count missing pairs at other publicly observed spans. Take unions within task. Do not score the remaining 101. No new model calls."))


def diagnose():
    plan = load(DIAG/"PLAN.json")
    path = DIAG/"SOURCE_CANDIDATES.json"
    assert sha(path) == plan["source_sha256"] and sha(__file__) == plan["runner_sha256"]
    gold_pin = load(OUT/"SCORES.json")
    scores = {v["case"]:v for v in gold_pin["per_case"]}
    sums = Counter()
    macro, opportunities = Counter(), Counter()
    per_task = []
    for row in load(path):
        case = row["case"]
        true = {tuple(p) for p in scores[case]["label_pairs"]}
        base = {tuple(p) for p in row["floor"]}
        assert base == {tuple(p) for p in scores[case]["arms"]["floor"]["pairs"]}
        missed = true - base
        counts = {"gold":len(true),"present":len(base & true),"missing":len(missed)}
        for name in ("selected","all_eligible_rivals","all_experts"):
            space = {tuple(v) for v in row[name]}
            counts[name] = len(space & missed)
            counts[name+"_proposed"] = len(space)
            macro[name] += (counts["present"]+counts[name])/len(true) if true else 0
            opportunities[name] += bool(space & missed)
        assert counts["selected"] <= counts["all_eligible_rivals"] <= counts["all_experts"]
        readers = set(row["reader_locations"])
        visible = set(row["observed_locations"])
        counts["missing_at_read_spans"] = sum(loc in readers for loc,cat in missed)
        counts["missing_at_other_visible_spans"] = sum(loc in visible-readers for loc,cat in missed)
        counts["missing_at_unavailable_spans"] = sum(loc not in visible for loc,cat in missed)
        assert sum(counts[n] for n in ("missing_at_read_spans","missing_at_other_visible_spans","missing_at_unavailable_spans")) == len(missed)
        sums.update(counts)
        per_task.append(dict(case=case,**counts))
    result = dict(n=len(per_task),counts=dict(sums), ceiling_macro_joint={k:v/len(per_task) for k,v in macro.items()},
                  tasks_with_recoverable_misses=dict(opportunities),per_task=per_task, plan_sha256=sha(DIAG/"PLAN.json"),
                  source_candidates_sha256=sha(path),pilot_scores_sha256=sha(OUT/"SCORES.json"),
                  new_model_calls=0,scope=plan["scope"])
    save(DIAG/"RESULT.json",result)
    print(json.dumps({k:v for k,v in result.items() if k in ("n","counts","ceiling_macro_joint","tasks_with_recoverable_misses")}))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","score"))
    freeze() if parser.parse_args().phase == "freeze" else diagnose()
