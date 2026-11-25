"""Learn evidence stopping and explanation switching from native failure replays."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import run_tau2_adaptive_evidence_planner as planner
import run_tau2_residual_experience as residual
from run_capability_pilot import read, sha, study
from v28_rsi.additive_io import durable_save as save

RUN = "tau2_learned_stopping_native90_20261110"
HERE = Path(__file__).resolve().parent
POLICIES = {
    "joint_reference": {},
    "switch_on_stall": {"switch_after":"stall","max_anchors":3},
    "switch_after_failed_joint": {"switch_after":"failure","max_anchors":3},
    "stop_after_two_supported": {"ready_after":2,"minimum_read_depth":1},
    "stop_when_next_chain_is_deep": {"ready_after":1,"minimum_read_depth":3},
    "stop_after_two_and_switch_on_stall": {
        "ready_after":2,"minimum_read_depth":1,"switch_after":"stall","max_anchors":3},
    "stop_before_deep_read_and_switch_on_stall": {
        "ready_after":1,"minimum_read_depth":3,"switch_after":"stall","max_anchors":3},
}
CHAIN = ("learned","joint","bottom_off","all_off")
ARMS = ("fixed",*CHAIN)


def training_failures():
    source=study(residual.TRAIN)
    protocol=read(source/"PROTOCOL.json")
    assert sha(source/"COHORT.json")==protocol["cohort_sha256"]
    for row in read(source/"COHORT.json"):
        i=row["ordinal"]
        if i>=90 or not residual.mms(row):
            continue
        path=source/"cases"/str(i)/"corex_evidence_fallback"/"RESULT.json"
        if not path.is_file():
            continue
        failure=read(path)
        if failure.get("success") or not failure.get("best") or not failure.get("history"):
            continue
        if failure.get("error") or any(failure.get(k,32)>=32 for k in ("native_queries","native_replays")):
            continue
        name,pin=list(protocol["case_files"][str(i)].items())[-1]
        upstream_path=HERE/name
        assert sha(upstream_path)==pin
        upstream=read(upstream_path)
        if not upstream.get("best"):
            continue
        prior={**failure,"queries":failure["native_queries"],"replays":failure["native_replays"]}
        trials=residual.actual_trials(prior,upstream)
        anchor=residual.select_anchor(trials)
        if anchor:
            yield row,prior,upstream,trials,anchor,path,upstream_path


def brief(result):
    steps=result.get("planning",[])
    return {"success":bool(result["success"]),"queries":result.get("added_queries",0),
            "replays":result.get("added_replays",0),
            "sufficient_stops":sum(t["event"]=="evidence_sufficient" for t in steps),
            "failure_switches":sum(t["event"]=="failure_prompted_switch" for t in steps),
            "anchor_switches":sum(t["event"]=="switch_explanation_anchor" for t in steps)}


def fit(out,knowledge):
    def train(item):
        row,prior,upstream,trials,anchor,path,upstream_path=item
        i=row["ordinal"]
        variants={}
        for name,policy in POLICIES.items():
            result=planner.run_joint(row,prior,upstream,trials,anchor,knowledge,policy=policy)
            save(out/"training"/str(i)/f"{name}.json",result)
            variants[name]=brief(result)
        return {"ordinal":i,"failure_receipt":path.relative_to(HERE).as_posix(),
                "failure_sha256":sha(path),"upstream_receipt":upstream_path.relative_to(HERE).as_posix(),
                "upstream_sha256":sha(upstream_path),"policies":variants}
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases=list(pool.map(train,training_failures()))
    assert cases and all(r["ordinal"]<90 for r in cases)
    reference="joint_reference"
    scores={}
    for name in POLICIES:
        scores[name]={k:sum(r["policies"][name][k] for r in cases) for k in next(iter(cases))["policies"][name]}
        scores[name]["lost_reference_successes"]=[r["ordinal"] for r in cases
            if r["policies"][reference]["success"] and not r["policies"][name]["success"]]
        scores[name]["new_successes"]=[r["ordinal"] for r in cases
            if r["policies"][name]["success"] and not r["policies"][reference]["success"]]
    admissible=[name for name in POLICIES if not scores[name]["lost_reference_successes"]]
    chosen=min(admissible,key=lambda name:(-scores[name]["success"],scores[name]["replays"],scores[name]["queries"]))
    policy={"selected":chosen,"policy":POLICIES[chosen],"n_training_failures":len(cases),
            "training_cases":cases,"training_scores":scores,
            "selection":"Admit only candidates preserving every joint-reference training success. Maximize native recoveries, then minimize replays and reads."}
    save(out/"TRAINED_POLICY.json",policy)
    print("FROZEN_POLICY",chosen,"train",len(cases),"scores",scores,flush=True)
    return policy


def compare(rows,left,right):
    wins=[r["ordinal"] for r in rows if r[left]["success"] and not r[right]["success"]]
    losses=[r["ordinal"] for r in rows if r[right]["success"] and not r[left]["success"]]
    return {"left":left,"right":right,"only_left":wins,"only_right":losses,"net":len(wins)-len(losses)}


def execute():
    out,source=study(RUN),study(residual.SOURCE)
    frozen,fixed=study(planner.JOINT_RUN),study(planner.RUN)
    seal=read(frozen/"FROZEN_REFERENCE.json")
    assert seal["success"]==68 and seal["n"]==90
    for name,pin in seal["sha256"].items():
        assert sha(frozen/name)==pin
    for d in (source,fixed):
        assert read(d/"STATUS.json")["stage"]=="complete"
        assert sha(d/"PREDICTIONS.json")==read(d/"PREDICTIONS_FROZEN.json")["sha256"]
    out.mkdir(exist_ok=False)
    snapshot=out/"code_snapshot"
    snapshot.mkdir()
    for path in (Path(__file__),Path(planner.__file__),Path(residual.__file__),Path(residual.tail.__file__)):
        (snapshot/path.name).write_bytes(path.read_bytes())
    knowledge=read(study(residual.RUN)/"PROTOCOL.json")["knowledge"]
    save(out/"STATUS.json",{"stage":"fitting","completed":0,"n":90})
    learned=fit(out,knowledge)
    # The held continuation is opened only after freezing the trained policy.
    protocol=read(source/"PROTOCOL.json")
    rows=read(source/"COHORT.json")
    assert [r["ordinal"] for r in rows]==list(range(90,180))
    reference={r["ordinal"]:r["joint"] for r in read(frozen/"PREDICTIONS.json")}
    fixed_predictions={r["ordinal"]:r["fixed"] for r in read(fixed/"PREDICTIONS.json")}
    save(out/"PROTOCOL.json",{"arms":ARMS,"cumulative":CHAIN,"model_calls":0,
        "frozen_joint_reference_sha256":sha(frozen/"FROZEN_REFERENCE.json"),
        "fixed_predictions_sha256":sha(fixed/"PREDICTIONS.json"),"live_model_source":residual.SOURCE,
        "source_predictions_sha256":sha(source/"PREDICTIONS.json"),"cohort_sha256":sha(source/"COHORT.json"),
        "policy_sha256":sha(out/"TRAINED_POLICY.json"),"code":{p.name:sha(p) for p in snapshot.iterdir()},
        "added_native_caps":{"queries":6,"replays":6},"total_native_caps":{"queries":32,"replays":32,"actions":10},
        "scope":"Native continuation on frozen real-model traces; original post-90 development cohort. Historical predictions and planning policy are not updated on these cases."})

    def task(row):
        i=row["ordinal"]
        prior,upstream,_=residual.archive_for(source,row,protocol,True)
        trials=residual.actual_trials(prior,upstream) if upstream else {}
        anchor=residual.select_anchor(trials)
        direct,direct_upstream,_=residual.archive_for(source,row,protocol,False)
        direct_trials=residual.actual_trials(direct,direct_upstream) if direct_upstream else {}
        direct_anchor=residual.select_anchor(direct_trials)
        result={"ordinal":i,"eligible":anchor is not None,"fixed":{
            "success":fixed_predictions[i]["success"],"queries":fixed_predictions[i]["added_queries"],
            "replays":fixed_predictions[i]["added_replays"],"anchor_switches":fixed_predictions[i]["anchor_switches"]}}
        branches={
            "joint":(prior,upstream,trials,anchor,None,True),
            "learned":(prior,upstream,trials,anchor,learned["policy"],True),
            "bottom_off":(prior,upstream,trials,anchor,None,False),
            "all_off":(direct,direct_upstream,direct_trials,direct_anchor,None,False),
        }
        for arm,(start,archive,candidates,best,policy,bottom) in branches.items():
            record=(planner.run_joint(row,start,archive,candidates,best,knowledge,policy=policy,bottom=bottom)
                    if best else {"success":start["success"]})
            save(out/"cases"/str(i)/arm/"RESULT.json",record)
            result[arm]=brief(record)
        assert (result["joint"]["success"],result["joint"]["queries"],result["joint"]["replays"])==(
            reference[i]["success"],reference[i]["added_queries"],reference[i]["added_replays"]), i
        return result

    predictions=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(task,rows):
            predictions.append(result)
            save(out/"PREDICTIONS_PARTIAL.json",predictions)
            save(out/"STATUS.json",{"stage":"evaluating","completed":len(predictions),"n":len(rows)})
    save(out/"PREDICTIONS.json",predictions)
    save(out/"PREDICTIONS_FROZEN.json",{"sha256":sha(out/"PREDICTIONS.json")})
    report={"n":len(rows),"model_calls":0,"training_failures":learned["n_training_failures"],"selected_policy":learned["selected"],
        "eligible":sum(r["eligible"] for r in predictions),
        "arms":{a:{k:sum(r[a].get(k,0) for r in predictions) for k in
            ("success","queries","replays","sufficient_stops","failure_switches","anchor_switches")} for a in ARMS},
        "paired":[compare(predictions,a,b) for a,b in (("learned","fixed"),*zip(CHAIN,CHAIN[1:]))]}
    save(out/"RESULTS.json",report)
    save(out/"STATUS.json",{"stage":"complete","completed":len(predictions),"n":len(rows)})
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    execute()
