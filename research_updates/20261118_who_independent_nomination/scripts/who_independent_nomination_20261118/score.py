"""Score sealed nominations and distinguish reachable alternatives from actual decisions."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s

POOLS=("seed","proposal","indexed","unnumbered")
CONTROLS=("seed","previous_terminal")


def parse(out,rows,records):
    parser=s.SOURCE["indexed"]/"code_snapshot/evaluate.py"
    assert s.sha(parser)==s.load(s.SOURCE["indexed"]/"PROTOCOL.json")["code"]["evaluate.py"]
    spec=importlib.util.spec_from_file_location("who_nomination_official_parser",parser)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    by_case={r["case"]:r for r in records}
    parsed={}
    for key in (*s.rules.ARMS,*POOLS):
        parsed[key]={}
        for group in ("Algorithm-Generated","Hand-Crafted"):
            selected=[r for r in rows if r["group"]==group]
            lines=[]
            for row in selected:
                item=by_case[row["case"]]
                decision=item[key] if key in POOLS else item["arms"][key]["decision"]
                if decision:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            prefix="DIAGNOSTIC_CANDIDATE" if key in POOLS else "OFFICIAL"
            path=out/f"{prefix}_{key}_{group}.txt"
            path.write_text("\n".join(lines),encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                values=mod.read_predictions(str(path))
            parsed[key].update({r["case"]:values.get(r["filename"],{}) for r in selected})
    return parsed,s.sha(parser)


def paired(rows,control):
    wins=[r["case"] for r in rows if r["arms"]["full"]["joint"] and not r["arms"][control]["joint"]]
    losses=[r["case"] for r in rows if not r["arms"]["full"]["joint"] and r["arms"][control]["joint"]]
    n=len(wins)+len(losses)
    return dict(wins=wins,losses=losses,ties=len(rows)-n,
                exact_two_sided_p=min(1.0,2*sum(comb(n,i) for i in range(min(len(wins),len(losses))+1))/2**n))


def summary(rows):
    names=(*s.rules.ARMS,*CONTROLS)
    return dict(n=len(rows),arms={name:{k:sum(r["arms"][name][k] for r in rows)
                for k in ("agent","step","joint","parsed","calls","tokens")} for name in names},
        full_vs={name:paired(rows,name) for name in names if name!="full"},
        acquisition_modes=dict(Counter(r["mode"] for r in rows)),
        indexed_status=dict(Counter(r["indexed_status"] for r in rows)),
        unnumbered_status=dict(Counter(r["unnumbered_status"] for r in rows)),
        nominated_outside_pair=sum(r["novel_candidate"] for r in rows),
        nominated_outside_steps=sum(r["novel_step"] for r in rows),
        valid_conditional_proposals=sum(r["has_proposal"] for r in rows),
        pool_joint_upper_before=sum(r["old_pool_hit"] for r in rows),
        pool_joint_upper_with_indexed=sum(r["extended_pool_hit"] for r in rows),
        new_cover_cases=[r["case"] for r in rows if r["extended_pool_hit"] and not r["old_pool_hit"]],
        full_uses_new_candidate=[r["case"] for r in rows if r["adopted_novel"]],
        full_uses_correct_new_candidate=[r["case"] for r in rows if r["adopted_novel"] and r["arms"]["full"]["joint"]],
        independent_confirmations=dict(Counter(r["support"] for r in rows if r["novel_candidate"])))


def main(out):
    rows=s.verify(out)
    audit=s.load(out/"OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==s.sha(out/"PREDICTIONS.json")
    for name,pin in s.load(out/"PREDICTIONS_FROZEN.json").items():
        assert s.sha(out/name)==pin
    records=s.load(out/"PREDICTIONS.json")
    assert [r["case"] for r in records]==[r["case"] for r in rows]
    parsed,pin=parse(out,rows,records)
    source={r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    old_scores={r["case"]:r for r in s.load(s.B.DEFAULT/"SCORES.json")["per_case"]}
    old_seed={r["case"]:r for r in s.load(s.B.SEPARATE/"SCORES.json")["per_case"]}
    data=[]
    for row,record in zip(rows,records,strict=True):
        cid=row["case"]
        meta=source[cid]
        assert s.sha(meta["source"])==meta["source_sha256"]
        truth=s.load(meta["source"])
        logic={}
        for arm,values in parsed.items():
            pred=values[cid]
            who=pred.get("predicted_agent")==str(truth["mistake_agent"])
            when=pred.get("predicted_step")==str(truth["mistake_step"])
            logic[arm]=dict(agent=who,step=when,joint=who and when,parsed=bool(pred))
        assert logic["seed"]==old_seed[cid]["seed"]
        arms={}
        for arm in s.rules.ARMS:
            arms[arm]=dict(**logic[arm],calls=1+len(record["charges"]),
                tokens=record["seed_charge"]["tokens"]+sum(c["tokens"] for c in record["charges"]))
        arms["seed"]=dict(**logic["seed"],calls=1,tokens=record["seed_charge"]["tokens"])
        arms["previous_terminal"]={k:old_scores[cid]["arms"]["terminal_routed"][k] for k in arms["seed"]}
        if record["mode"]=="compact_budget_fallback":
            assert arms["full"]==arms["previous_terminal"]
        independent=record["indexed"]
        old_candidates=[v for v in (record["seed"],record["proposal"]) if v is not None]
        novel=independent is not None and independent not in old_candidates
        novel_step=novel and independent["step"] not in [c["step"] for c in old_candidates]
        prev_hit=logic["seed"]["joint"] or logic["proposal"]["joint"]
        support="original_agrees" if independent and record["unnumbered"]==independent else record["unnumbered_status"]
        data.append(dict(case=cid,group=row["group"],phase=row["phase"],mode=record["mode"],
            arms=arms,indexed_status=record["indexed_status"],unnumbered_status=record["unnumbered_status"],
            novel_candidate=novel,novel_step=novel_step,has_proposal=bool(record["proposal"]),support=support,
            old_pool_hit=prev_hit,extended_pool_hit=prev_hit or logic["indexed"]["joint"],
            adopted_novel=novel and record["arms"]["full"]["decision"]==independent,
            candidates={k:logic[k]["joint"] for k in POOLS}))
    subsets={"all":data}
    for key,names in (("group",("Algorithm-Generated","Hand-Crafted")),("phase",("calibration","evaluation"))):
        subsets.update({name:[r for r in data if r[key]==name] for name in names})
    result=dict(passed=True,summary={name:summary(rs) for name,rs in subsets.items()},per_case=data,
                development_only=True,independent_sampling=False,new_calls=0,actual_historical_cost_cny=None,
                protocol_sha256=s.sha(out/"PROTOCOL.json"),predictions_sha256=audit["predictions_sha256"],
                audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"),scorer_sha256=pin)
    for arm in s.rules.ARMS:
        metrics=result["summary"]["all"]["arms"][arm]
        assert (metrics["calls"],metrics["tokens"])==(audit["calls_including_seeds"],audit["tokens_including_seeds"])
    s.save(out/"SCORES.json",result)
    s.save(out/"DONE.json",dict(passed=True,score_sha256=s.sha(out/"SCORES.json"),audit_sha256=result["audit_sha256"]))
    total=result["summary"]["all"]
    print(json.dumps(dict(joint={k:v["joint"] for k,v in total["arms"].items()},
        pool=[total["pool_joint_upper_before"],total["pool_joint_upper_with_indexed"]],
        novel=total["nominated_outside_steps"],realized=len(total["full_uses_correct_new_candidate"]),new_calls=0)))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=s.OUT)
    main(ap.parse_args().out.resolve())
