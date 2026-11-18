"""Score the independently executed fixed routes, with paired resource-aware controls."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def official(out,rows,records):
    path=s.N.SOURCE["indexed"]/"code_snapshot/evaluate.py"
    assert s.sha(path)==s.load(s.N.SOURCE["indexed"]/"PROTOCOL.json")["code"]["evaluate.py"]
    spec=importlib.util.spec_from_file_location("graph_deployment_official",path)
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    result={a:{} for a in s.ARMS}
    for arm in s.ARMS:
        for group in ("Algorithm-Generated","Hand-Crafted"):
            selected=[(r,p) for r,p in zip(rows,records,strict=True) if r["group"]==group]
            lines=[]
            for r,p in selected:
                v=p["arms"][arm]["parsed"]
                if v:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {v['predicted_agent']}\nStep Number: {v['predicted_step']}\n")
            file=out/f"OFFICIAL_{arm}_{group}.txt"
            file.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                got=scorer.read_predictions(str(file))
            result[arm].update({r["case"]:got.get(r["filename"]) for r,_ in selected})
    return result,s.sha(path)


def compare(rows,arm,control):
    wins=[r["case"] for r in rows if r["arms"][arm]["joint"] and not r["arms"][control]["joint"]]
    losses=[r["case"] for r in rows if r["arms"][control]["joint"] and not r["arms"][arm]["joint"]]
    n=len(wins)+len(losses)
    tail=sum(comb(n,i) for i in range(min(len(wins),len(losses))+1))/2**n
    return dict(wins=wins,losses=losses,ties=len(rows)-n,exact_two_sided_p=min(1.,2*tail))


def summary(rows):
    return dict(n=len(rows),arms={a:{k:sum(r["arms"][a][k] for r in rows) for k in ("agent","step","joint","parsed","calls","tokens")}
                                  for a in s.ARMS},routes=dict(Counter(r["route"] for r in rows)),
                full_vs={a:compare(rows,"recover",a) for a in s.ARMS if a!="recover"},
                all_vs_compact={a:compare(rows,a,"compact") for a in s.ARMS if a!="compact"},
                recovery_outcomes=dict(Counter(r["recovery_status"] for r in rows if r["recovery_status"])),
                recover_only_correct=[r["case"] for r in rows if r["arms"]["recover"]["joint"]
                                      and not r["arms"]["compact"]["joint"] and not r["graph_hit"]],
                union_compact_graph_recover=sum(r["arms"]["compact"]["joint"] or r["graph_hit"] or r["arms"]["recover"]["joint"] for r in rows))


def main(out):
    rows=s.verify(out)
    pins=s.load(out/"PREDICTIONS_FROZEN.json")
    assert all(s.sha(out/n)==v for n,v in pins.items())
    audit=s.load(out/"OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==s.sha(out/"PREDICTIONS.json")
    records=s.load(out/"PREDICTIONS.json")
    parsed,parser_pin=official(out,rows,records)
    meta={r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    control={r["case"]:r["arms"] for r in s.load(s.B.DEFAULT/"SCORES.json")["per_case"]}
    graphs={r["case"]:r["arms"]["core_budget"] for r in s.load(s.G.OUT/"SCORES.json")["per_case"]}
    static_eval={r["case"]:r["arms"]["without_both"] for r in s.load(s.P.OUT/"SCORES.json")["per_case"] if r["phase"]=="evaluation"}
    scored=[]
    for r,p in zip(rows,records,strict=True):
        cid=r["case"]
        assert cid==p["case"] and s.sha(meta[cid]["source"])==meta[cid]["source_sha256"]
        gold=s.load(meta[cid]["source"])
        arms={}
        for arm in s.ARMS:
            val=parsed[arm][cid]
            assert val==p["arms"][arm]["parsed"]
            value=val or {}
            who=value.get("predicted_agent")==str(gold["mistake_agent"])
            when=value.get("predicted_step")==str(gold["mistake_step"])
            charges=p["arms"][arm]["charges"]
            arms[arm]=dict(agent=who,step=when,joint=who and when,parsed=bool(val),calls=1+len(charges),
                           tokens=p["seed_charge"]["tokens"]+sum(c["tokens"] for c in charges))
        for arm,reference in (("compact",control[cid]["terminal_routed"]),
                              ("static_graph",graphs[cid] if p["route"]=="graph" else control[cid]["terminal_routed"])):
            assert all(reference[k]==v for k,v in arms[arm].items())
        if cid in static_eval:
            old=static_eval[cid]
            assert all(arms["static_graph"][k]==old[k] for k in ("agent","step","joint","parsed"))
            assert (arms["static_graph"]["calls"],arms["static_graph"]["tokens"])==(old["deployment_calls"],old["deployment_tokens"])
        scored.append(dict(case=cid,group=r["group"],phase=r["phase"],route=p["route"],arms=arms,graph_hit=graphs[cid]["joint"],
                           recovery_status=p["recovery_status"]))
    groups={"all":scored}
    for field,values in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted")),("route",("graph","compact"))):
        groups.update({v:[r for r in scored if r[field]==v] for v in values})
    result=dict(passed=True,summary={k:summary(v) for k,v in groups.items()},per_case=scored,
                audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"),predictions_sha256=audit["predictions_sha256"],
                protocol_sha256=audit["protocol_sha256"],parser_sha256=parser_pin,previous_exposure=True,new_calls=0)
    s.save(out/"SCORES.json",result)
    s.save(out/"DONE.json",dict(passed=True,score_sha256=s.sha(out/"SCORES.json"),audit_sha256=result["audit_sha256"]))
    g=result["summary"]["all"]
    print(json.dumps(dict(scores=g["arms"],paired_vs_compact=g["all_vs_compact"]["recover"],recovery=g["recovery_outcomes"],
                          union=g["union_compact_graph_recover"])),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=s.OUT)
    main(ap.parse_args().out.resolve())
