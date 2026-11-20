"""Diagnose frozen misses with the official candidate exports; decisions are already sealed."""
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json

from verify import B, DEPLOY, OUT, load, save, sha


def main():
    single=load(OUT/"AUDIT.json")
    assert single["passed"] and single["decisions_sha256"]==sha(OUT/"DECISIONS.json")
    root=B.PROJECT/"runs"
    nomination=root/"who_independent_nomination184_20261118_01"
    graph=root/"who_graph_competition184_20261118_01"
    inputs={}
    for d in (DEPLOY,nomination,graph):
        assert load(d/"DONE.json")["score_sha256"]==sha(d/"SCORES.json")
        inputs[d.name]=sha(d/"SCORES.json")
    short={r["case"]:r["arms"] for r in load(DEPLOY/"SCORES.json")["per_case"]}
    g={r["case"]:r["arms"]["core_budget"]["joint"] for r in load(graph/"SCORES.json")["per_case"]}
    nominees={r["case"]:r for r in load(nomination/"SCORES.json")["per_case"]}
    path=B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert sha(path)==single["official_parser_sha256"]
    spec=importlib.util.spec_from_file_location("failure_coverage_official",path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    sources={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    rows=load(DEPLOY/"PUBLIC_COHORT.json")
    diagnostic={}
    for group in ("Algorithm-Generated","Hand-Crafted"):
        for name in ("seed","proposal","indexed"):
            file=nomination/f"DIAGNOSTIC_CANDIDATE_{name}_{group}.txt"
            with redirect_stdout(io.StringIO()):
                diagnostic[group,name]=parser.read_predictions(str(file))
            inputs[file.name]=sha(file)
    data=[]
    for r in rows:
        cid=r["case"]
        assert sha(sources[cid]["source"])==sources[cid]["source_sha256"]
        truth=load(sources[cid]["source"])
        options=[diagnostic[r["group"],n].get(r["filename"],{}) for n in ("seed","proposal","indexed")]
        actors=[v.get("predicted_agent")==str(truth["mistake_agent"]) for v in options]
        steps=[v.get("predicted_step")==str(truth["mistake_step"]) for v in options]
        hits=[a and b for a,b in zip(actors,steps,strict=True)]
        assert any(hits)==nominees[cid]["extended_pool_hit"] and any(hits[:2])==nominees[cid]["old_pool_hit"]
        final=short[cid]["stop_at_trigger"]
        tier="original_pair" if any(hits[:2]) else ("indexed_only" if hits[2] else "outside_three")
        kinds=("actor" if any(actors) else "")+("step" if any(steps) else "")
        union=short[cid]["compact"]["joint"] or g[cid] or final["joint"]
        data.append(dict(case=cid,final_joint=final["joint"],final_agent=final["agent"],final_step=final["step"],
                         coverage=tier,coordinates=kinds or "neither",three_policy_union=union,
                         four_policy_union=union or nominees[cid]["arms"]["full"]["joint"]))
    misses=[r for r in data if not r["final_joint"]]
    summary=dict(n=len(data),misses=len(misses),miss_coverage=dict(Counter(r["coverage"] for r in misses)),
                 missing_from_three=dict(Counter(r["coordinates"] for r in misses if r["coverage"]=="outside_three")),
                 missed_final_coordinate=dict(Counter("actor_only" if r["final_agent"] else ("step_only" if r["final_step"] else "neither") for r in misses)),
                 union_of_three_frozen_outputs=sum(r["three_policy_union"] for r in data),
                 union_if_adding_frozen_independent_output=sum(r["four_policy_union"] for r in data))
    save(OUT/"FAILURE_COVERAGE.json",dict(passed=True,summary=summary,per_case=data,input_sha256=inputs,
         official_parser_sha256=sha(path),after_prediction_seal=True,count_is_not_policy_score=True))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
