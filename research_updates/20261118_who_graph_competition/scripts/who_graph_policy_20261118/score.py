"""Score frozen deployments and charge the auxiliary calibration feedback separately."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path

import study as s


def read_outputs(out,rows,preds):
    path=s.N.SOURCE["indexed"]/"code_snapshot/evaluate.py"
    assert s.sha(path)==s.load(s.N.SOURCE["indexed"]/"PROTOCOL.json")["code"]["evaluate.py"]
    spec=importlib.util.spec_from_file_location("graph_policy_official_parser",path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    result={a:{} for a in s.ARMS}
    for arm in s.ARMS:
        for group in ("Algorithm-Generated","Hand-Crafted"):
            selected=[(r,p) for r,p in zip(rows,preds,strict=True) if r["group"]==group]
            lines=[]
            for row,pred in selected:
                val=pred["arms"][arm]["parsed"]
                if val:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {val['predicted_agent']}\nStep Number: {val['predicted_step']}\n")
            file=out/f"OFFICIAL_{arm}_{group}.txt"
            file.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                found=parser.read_predictions(str(file))
            result[arm].update({r["case"]:found.get(r["filename"]) for r,_ in selected})
    return result,s.sha(path)


def paired(rows,control):
    wins=[r["case"] for r in rows if r["arms"]["full"]["joint"] and not r["arms"][control]["joint"]]
    losses=[r["case"] for r in rows if not r["arms"]["full"]["joint"] and r["arms"][control]["joint"]]
    n=len(wins)+len(losses)
    tail=sum(comb(n,j) for j in range(min(len(wins),len(losses))+1))/2**n
    return dict(wins=wins,losses=losses,ties=len(rows)-n,exact_two_sided_p=min(1.,2*tail))


def summary(rows):
    names=(*s.ARMS,"previous_compact","previous_graph")
    metrics=("agent","step","joint","parsed","deployment_calls","deployment_tokens","feedback_calls","feedback_tokens")
    return dict(n=len(rows),arms={a:{k:sum(r["arms"][a][k] for r in rows) for k in metrics} for a in names},
        full_vs={a:paired(rows,a) for a in names if a!="full"},
        routes={a:dict(Counter(r["arms"][a]["engine"] for r in rows)) for a in s.ARMS},
        vetoes={a:sum(r["arms"][a]["veto"] for r in rows) for a in s.ARMS},
        source_context=dict(Counter(r["bucket"] for r in rows)),
        candidate_selection_bound=dict(both=sum(r["arms"]["previous_compact"]["joint"] and r["arms"]["previous_graph"]["joint"] for r in rows),
            either=sum(r["arms"]["previous_compact"]["joint"] or r["arms"]["previous_graph"]["joint"] for r in rows),
            compact_only=sum(r["arms"]["previous_compact"]["joint"] and not r["arms"]["previous_graph"]["joint"] for r in rows),
            graph_only=sum(r["arms"]["previous_graph"]["joint"] and not r["arms"]["previous_compact"]["joint"] for r in rows)))


def main(out):
    rows=s.verify(out)
    pins=s.load(out/"PREDICTIONS_FROZEN.json")
    assert all(s.sha(out/n)==pin for n,pin in pins.items())
    audit=s.load(out/"OFFLINE_AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==s.sha(out/"PREDICTIONS.json") and audit["evaluation_state_updates"]==0
    preds=s.load(out/"PREDICTIONS.json")
    by_arm,parser_pin=read_outputs(out,rows,preds)
    meta={r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    compact={r["case"]:r["arms"] for r in s.load(s.B.DEFAULT/"SCORES.json")["per_case"]}
    graph={r["case"]:r["arms"]["core_budget"] for r in s.load(s.G.OUT/"SCORES.json")["per_case"]}
    scored=[]
    for row,record in zip(rows,preds,strict=True):
        cid=row["case"]
        assert cid==record["case"] and s.sha(meta[cid]["source"])==meta[cid]["source_sha256"]
        truth=s.load(meta[cid]["source"])
        fee=(record["feedback"] or {}).get("charge")
        arms={}
        for arm,detail in record["arms"].items():
            val=by_arm[arm][cid]
            assert val==detail["parsed"]
            used=val or {}
            who=used.get("predicted_agent")==str(truth["mistake_agent"])
            when=used.get("predicted_step")==str(truth["mistake_step"])
            arms[arm]=dict(agent=who,step=when,joint=who and when,parsed=bool(val),engine=detail["engine"],veto=detail["veto"],
                deployment_calls=1+len(detail["charged"]),deployment_tokens=record["seed_charge"]["tokens"]+sum(c["tokens"] for c in detail["charged"]),
                feedback_calls=int(fee is not None),feedback_tokens=fee["tokens"] if fee else 0)
            check=None
            local=arm!="without_local_competition" or row["phase"]=="calibration"
            if detail["engine"]=="compact":
                check=compact[cid]["terminal_routed" if local else "without_local_review"]
            elif local and not detail["veto"]:
                check=graph[cid]
            if check:
                assert all(check[k]==arms[arm][k] for k in ("agent","step","joint","parsed"))
                assert check["calls"]==arms[arm]["deployment_calls"] and check["tokens"]==arms[arm]["deployment_tokens"]
        for name,old in (("previous_compact",compact[cid]["terminal_routed"]),("previous_graph",graph[cid])):
            arms[name]={k:old[k] for k in ("agent","step","joint","parsed")}
            arms[name].update(deployment_calls=old["calls"],deployment_tokens=old["tokens"],feedback_calls=0,feedback_tokens=0)
        scored.append(dict(case=cid,phase=row["phase"],group=row["group"],bucket=record["bucket"],arms=arms))
    groups={"all":scored}
    for k,vs in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted")),("bucket",s.policy.BUCKETS)):
        groups.update({v:[r for r in scored if r[k]==v] for v in vs})
    result=dict(passed=True,summary={k:summary(rs) for k,rs in groups.items()},per_case=scored,
        protocol_sha256=s.sha(out/"PROTOCOL.json"),audit_sha256=s.sha(out/"OFFLINE_AUDIT.json"),
        predictions_sha256=audit["predictions_sha256"],trained_sha256=audit["trained_sha256"],parser_sha256=parser_pin,
        model="deepseek-flash",new_paid_calls=0,actual_historical_billing_cny=None,historical_development=True)
    s.save(out/"SCORES.json",result)
    s.save(out/"DONE.json",dict(passed=True,score_sha256=s.sha(out/"SCORES.json"),audit_sha256=result["audit_sha256"]))
    print(json.dumps(dict(joint={g:{a:m["joint"] for a,m in x["arms"].items()} for g,x in result["summary"].items()
                            if g in ("all","calibration","evaluation")},
        held_routes=result["summary"]["evaluation"]["routes"],whole_bound=result["summary"]["all"]["candidate_selection_bound"])),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=s.OUT)
    main(parser.parse_args().out.resolve())
