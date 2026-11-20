"""Use the unmodified official parser after the substitution plans and predictions are sealed."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def exports(out,rows,preds):
    scorer=s.N.SOURCE["indexed"]/"code_snapshot/evaluate.py"
    assert s.sha(scorer)==s.load(s.N.SOURCE["indexed"]/"PROTOCOL.json")["code"]["evaluate.py"]
    spec=importlib.util.spec_from_file_location("who_substitution_parser",scorer)
    official=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    parsed={}
    for arm in s.policy.ARMS:
        parsed[arm]={}
        for group in ("Algorithm-Generated","Hand-Crafted"):
            data=[(r,p) for r,p in zip(rows,preds,strict=True) if r["group"]==group]
            lines=[]
            for r,p in data:
                d=p["arms"][arm]["decision"]
                if d:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            file=out/f"OFFICIAL_{arm}_{group}.txt"
            file.write_text("\n".join(lines),encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                got=official.read_predictions(str(file))
            parsed[arm].update({r["case"]:got.get(r["filename"],{}) for r,_ in data})
    return parsed,s.sha(scorer)


def pairs(rs,other):
    w=[r["case"] for r in rs if r["arms"]["full"]["joint"] and not r["arms"][other]["joint"]]
    l=[r["case"] for r in rs if r["arms"][other]["joint"] and not r["arms"]["full"]["joint"]]
    n=len(w)+len(l)
    return dict(wins=w,losses=l,ties=len(rs)-n,exact_two_sided_p=min(1.0,2*sum(comb(n,i) for i in range(min(len(w),len(l))+1))/2**n))


def summarize(rs):
    return dict(n=len(rs),arms={a:{k:sum(r["arms"][a][k] for r in rs)
        for k in ("agent","step","joint","parsed","calls","tokens")} for a in s.policy.ARMS},
        full_vs={a:pairs(rs,a) for a in s.policy.ARMS if a!="full"},
        boundaries=dict(Counter(r["boundary"] for r in rs)),triggered=sum(r["used"] for r in rs),
        on_primary_substitutions=dict(Counter(r["support"] or "none" for r in rs if r["used"])),
        newly_adopted_outside_pair=[r["case"] for r in rs if r["novel_adopted"]],
        newly_adopted_correct=[r["case"] for r in rs if r["novel_adopted"] and r["arms"]["full"]["joint"]])


def main(out):
    rows=s.verify(out)
    assert s.load(out/"PREDICTIONS_FROZEN.json")=={n:s.sha(out/n) for n in ("PROTOCOL.json","PLANS.json","PREDICTIONS.json")}
    audit=s.load(out/"OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==s.sha(out/"PREDICTIONS.json")
    predicts=s.load(out/"PREDICTIONS.json")
    assert [r["case"] for r in rows]==[r["case"] for r in predicts]
    parsed,pin=exports(out,rows,predicts)
    metadata={r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    parent={r["case"]:r for r in s.load(s.B.DEFAULT/"SCORES.json")["per_case"]}
    results=[]
    for r,p in zip(rows,predicts,strict=True):
        cid=r["case"]
        src=metadata[cid]
        assert s.sha(src["source"])==src["source_sha256"]
        truth=s.load(src["source"])
        arms={}
        for arm in s.policy.ARMS:
            parsed_value=parsed[arm][cid]
            who=parsed_value.get("predicted_agent")==str(truth["mistake_agent"])
            when=parsed_value.get("predicted_step")==str(truth["mistake_step"])
            charges=(p["nomination"] if p["selected"][arm] else p["parent"])["charges"]
            arms[arm]=dict(agent=who,step=when,joint=who and when,parsed=bool(parsed_value),
                calls=1+len(charges),tokens=p["seed_charge"]["tokens"]+sum(c["tokens"] for c in charges))
        assert all(parent[cid]["arms"]["terminal_routed"][k]==v for k,v in arms["reference"].items())
        if not p["selected"]["full"]:
            assert arms["full"]==arms["reference"] and p["arms"]["full"]==p["arms"]["reference"]
        nomination=p["nomination"] or {}
        results.append(dict(case=cid,group=r["group"],phase=r["phase"],arms=arms,boundary=p["boundary"],
            used=p["selected"]["full"],support=nomination.get("corroboration"),
            novel_adopted=bool(p["selected"]["full"] and p["arms"]["full"]["status"]=="committed" and nomination["target"]!=p["proposal"])))
    groups={"all":results}
    for key,vs in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted"))):
        groups.update({v:[r for r in results if r[key]==v] for v in vs})
    report=dict(passed=True,summary={k:summarize(v) for k,v in groups.items()},per_case=results,
        new_calls=0,shared_model_draws=True,development_only=True,actual_historical_cost_cny=None,
        audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"),predictions_sha256=audit["predictions_sha256"],
        plans_sha256=audit["plans_sha256"],protocol_sha256=audit["protocol_sha256"],official_parser_sha256=pin)
    s.save(out/"SCORES.json",report)
    s.save(out/"DONE.json",dict(passed=True,score_sha256=s.sha(out/"SCORES.json"),audit_sha256=report["audit_sha256"]))
    print(json.dumps(dict(joint={g:{k:d["joint"] for k,d in v["arms"].items()} for g,v in report["summary"].items()},
                          primary_triggered=report["summary"]["all"]["triggered"],new_calls=0)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=s.OUT)
    main(parser.parse_args().out.resolve())
