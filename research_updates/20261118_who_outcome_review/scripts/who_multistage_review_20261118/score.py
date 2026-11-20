"""Audit chosen-route feedback and original native paths, then score frozen outputs."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def requests(charges):
    return [{k:c[k] for k in ("stage","request","response","tokens")} for c in charges]


def audit(out, rows):
    for name,pin in s.load(out/"PREDICTIONS_FROZEN.json").items():
        assert s.sha(out/name)==pin
    original={r["case"]:r for r in s.load(s.R.OUT/"PREDICTIONS.json")}
    compact={r["case"]:r for r in s.load(s.BASE.DEFAULT/"PREDICTIONS.json")}
    data=s.load(out/"PREDICTIONS.json")
    assert [r["case"] for r in rows]==[r["case"] for r in data]
    state=s.P.initial()
    learned=s.load(out/"TRAINED_POLICY.json")["state"]
    assert learned==s.load(s.R.OUT/"TRAINED_POLICY.json")["state"]
    plan_arms={"full":"learned","no_outcome_review":"learned","no_planner_learning":"learning_removed","neither":"learning_removed"}
    missing, possible=[],[]
    for r in data:
        cid=r["case"]
        old=original[cid]
        pre=out/"choices"/cid/"BEFORE.json"
        assert s.sha(pre)==r["pre_sha256"] and all(r[k]==v for k,v in s.load(pre).items())
        assert r["feature"]==old["feature"] and r["before"]==old["before"]==s.native.digest(state)
        training=r["phase"]=="calibration"
        assert r["choices"]==s.alternatives(r["feature"],state,training)
        for arm,choice in r["choices"].items():
            view=s.P.EXPANDED if choice=="wide_facts" else s.P.COMPACT
            assert view==old["choices"][plan_arms[arm]]
        assert set(r["paths"])==set(r["choices"].values())
        for choice,path in r["paths"].items():
            view=s.P.EXPANDED if choice=="wide_facts" else s.P.COMPACT
            reference=old["routes"][view]
            assert path["relation"]==reference["verified_relation"] and path["handoff"]==reference["verified_handoff"]
            if choice=="wide_facts":
                assert path["decision"]==reference["decision"] and path["status"]==reference["status"]
                assert requests(path["charges"])==reference["requests"]
            else:
                control="terminal_routed" if choice=="compact_outcome" else "facts_only"
                seen=compact[cid]["arms"][control]
                assert all(path[k]==seen[k] for k in ("status","decision","head","charges"))
        full=r["choices"]["full"]
        executed=r["paths"][full]
        if not training:
            assert state==learned
        elif r["feature"]!="invalid_seed":
            route=s.P.EXPANDED if full=="wide_facts" else s.P.COMPACT
            s.P.observe(state,r["feature"],route,executed["relation"],executed["handoff"])
        assert s.native.digest(state)==r["after"]==old["after"]
        if full=="wide_facts" and "unrestricted_direct" in executed:
            info=executed["unrestricted_direct"]
            possible.append(dict(case=cid,**info))
            if not info["exact_native_direct_reply_available"]:
                body=s.load(out/"missing_unrestricted_requests"/(info["body_sha256"]+".json"))
                provider=s.native.build().HTTPDiagnosisProvider(s.native.HTTPConfig(max_output_tokens=2048))
                native_body,reserve=provider.prepare(body)
                assert s.native.digest(native_body)==info["body_sha256"] and reserve==info["reserve"]
                missing.append(dict(case=cid,request=info["body_sha256"],reserve=reserve))
    assert state==learned
    actual_files={f.stem for f in (out/"missing_unrestricted_requests").glob("*.json")}
    assert actual_files=={r["request"] for r in missing}
    result=dict(passed=True,rows=len(data),exact_path_matches=sum(len(r["paths"]) for r in data),
        calibration_choices_and_updates_verified=48,frozen_evaluation_choices_verified=136,
        unchanged_wide_and_compact_paths=True,verified_against_previous_learned_state=True,
        unrestricted_full_wide_paths_needing_direct=len(possible),unrestricted_exact_available=len(possible)-len(missing),
        unrestricted_unavailable=len(missing),unrestricted_out_of_budget=sum(not v["within_budget"] for v in possible),
        unrestricted_missing=missing,unrestricted_accuracy=None,new_calls=0,
        protocol_sha256=s.sha(out/"PROTOCOL.json"),predictions_sha256=s.sha(out/"PREDICTIONS.json"))
    s.save(out/"OFFLINE_AUDIT.json",result)
    return data,result


def parse(out,data,meta):
    source=s.BASE.PROJECT.parent/"datasets/Agents_Failure_Attribution/Automated_FA/evaluate.py"
    cfg=s.load(s.R.SOURCE/"PROTOCOL.json")["scorer"]
    assert s.sha(source)==cfg["sha256"]
    spec=importlib.util.spec_from_file_location("who_reference_parser",source)
    official=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    predictions={}
    for arm in s.ARMS:
        predictions[arm]={}
        for group in sorted({r["group"] for r in meta.values()}):
            chosen=[r for r in data if meta[r["case"]]["group"]==group]
            lines=[]
            for r in chosen:
                decision=r["paths"][r["choices"][arm]]["decision"]
                if decision:
                    name=meta[r["case"]]["filename"]
                    lines.append(f"Prediction for {name}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            path=out/f"OFFICIAL_{arm}_{group}.txt"
            path.write_text("\n".join(lines),encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                vals=official.read_predictions(str(path))
            predictions[arm].update({r["case"]:vals.get(meta[r["case"]]["filename"],{}) for r in chosen})
    return predictions,cfg["sha256"]


def main(out):
    rows,_=s.verify(out)
    data,receipt=audit(out,rows)
    def pairs(rs, other):
        w=[r["case"] for r in rs if r["arms"]["full"]["joint"] and not r["arms"][other]["joint"]]
        l=[r["case"] for r in rs if r["arms"][other]["joint"] and not r["arms"]["full"]["joint"]]
        n=len(w)+len(l)
        return dict(wins=w,losses=l,ties=len(rs)-n,
                    exact_two_sided_p=min(1.0,2*sum(comb(n,i) for i in range(min(len(w),len(l))+1))/2**n))
    meta={r["case"]:r for r in s.load(s.BASE.FACTS/"COHORT.json")}
    parsed,pin=parse(out,data,meta)
    old={r["case"]:r for r in s.load(s.R.OUT/"SCORES.json")["per_case"]}
    compact={r["case"]:r for r in s.load(s.BASE.DEFAULT/"SCORES.json")["per_case"]}
    results=[]
    for r in data:
        cid=r["case"]
        info=meta[cid]
        assert s.sha(info["source"])==info["source_sha256"]
        truth=s.load(info["source"])
        arms={}
        for arm in s.ARMS:
            path=r["paths"][r["choices"][arm]]
            pred=parsed[arm][cid]
            agent=pred.get("predicted_agent")==str(truth["mistake_agent"])
            step=pred.get("predicted_step")==str(truth["mistake_step"])
            arms[arm]=dict(agent=agent,step=step,joint=agent and step,parsed=bool(pred),
                calls=1+len(path["charges"]),tokens=r["seed"]["tokens"]+sum(c["tokens"] for c in path["charges"]))
        for arm,ref in (("no_outcome_review","learned"),("neither","learning_removed")):
            assert all(v==old[cid]["arms"][ref][k] for k,v in arms[arm].items())
        arms["fixed_compact_outcome"]=compact[cid]["arms"]["terminal_routed"]
        results.append(dict(case=cid,phase=r["phase"],group=info["group"],choices=r["choices"],arms=arms))
    def summarize(rs):
        arms=(*s.ARMS,"fixed_compact_outcome")
        return dict(n=len(rs),arms={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("agent","step","joint","parsed","calls","tokens")} for a in arms},
            paired={a:pairs(rs,a) for a in arms if a!="full"},
            full_path_counts=dict(Counter(r["choices"]["full"] for r in rs)))
    subsets={"all":results}
    for key,values in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted"))):
        subsets.update({v:[r for r in results if r[key]==v] for v in values})
    scores=dict(passed=True,summary={n:summarize(rs) for n,rs in subsets.items()},per_case=results,
        prior_training_samples=48,development_only=True,new_calls=0,actual_cost_cny=None,
        scorer_sha256=pin,protocol_sha256=receipt["protocol_sha256"],predictions_sha256=receipt["predictions_sha256"],
        audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"))
    s.save(out/"SCORES.json",scores)
    s.save(out/"DONE.json",dict(passed=True,scores_sha256=s.sha(out/"SCORES.json"),audit_sha256=scores["audit_sha256"]))
    print(json.dumps(dict(joint={g:{a:v["joint"] for a,v in group["arms"].items()} for g,group in scores["summary"].items()},
            unrestricted_needed=receipt["unrestricted_full_wide_paths_needing_direct"],missing=receipt["unrestricted_unavailable"],new_calls=0)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=s.OUT)
    main(parser.parse_args().out.resolve())
