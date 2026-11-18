"""Apply the official parser and marginal scorer after a sealed, independently reproduced run."""
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path
import tempfile

import study as s


def parser():
    path=s.B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert s.sha(path)==s.load(s.PARENT/"AUDIT.json")["scorer_sha256"]
    spec=importlib.util.spec_from_file_location("observed_requirement_official_scorer",path)
    official=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    return official,s.sha(path)


def exported(official,folder,arm,rows,predictions):
    decoded={}
    for group in ("Algorithm-Generated","Hand-Crafted"):
        subset=[r for r in rows if r["group"]==group]
        lines=[]
        for r in subset:
            d=predictions[r["case"]]
            if d:
                lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
        file=folder/f"OFFICIAL_{arm}_{group}.txt"
        file.write_bytes("\n".join(lines).encode("utf-8"))
        with redirect_stdout(io.StringIO()):
            parsed=official.read_predictions(str(file))
        decoded.update({r["case"]:parsed.get(r["filename"],{}) for r in subset})
    return decoded


def pairs(values,arm,reference):
    wins=[v["case"] for v in values if v["arms"][arm]["joint"] and not v["arms"][reference]["joint"]]
    losses=[v["case"] for v in values if v["arms"][reference]["joint"] and not v["arms"][arm]["joint"]]
    n=len(wins)+len(losses)
    pv=min(1.,2*sum(comb(n,i) for i in range(min(len(wins),len(losses))+1))/2**n)
    return dict(wins=wins,losses=losses,ties=len(values)-n,exact_p=pv)


def benchmark(output,rows,records,arms,primary,baseline):
    official,pin=parser()
    source={r["case"]:r for r in s.load(s.B.FACTS/"COHORT.json")}
    prior={r["case"]:r["arms"]["owned_certificate"] for r in
           s.load(s.B.PROJECT/"runs/who_distinguishing_actions184_20261118_01/SCORES.json")["per_case"]}
    gold={}
    data={}
    for row,v in zip(rows,records,strict=True):
        cid=row["case"]
        assert cid==v["case"] and s.sha(source[cid]["source"])==source[cid]["source_sha256"]
        gold[cid]=official.read_actual_data(source[cid]["source"])
        assert None not in gold[cid]
        data[cid]=dict(case=cid,phase=row["phase"],group=row["group"],arms={})
    for arm in arms:
        decoded=exported(official,output,arm,rows,{r["case"]:r["arms"][arm]["decision"] for r in records})
        for rec in records:
            cid=rec["case"]
            who,step=gold[cid]
            got=decoded[cid]
            a,t=got.get("predicted_agent")==who, got.get("predicted_step")==step
            data[cid]["arms"][arm]=dict(actor=a,step=t,joint=a and t,changed=rec["arms"][arm]["decision"]!=rec["base"],
                actor_changed=bool(rec["base"] and rec["arms"][arm]["decision"] and rec["base"]["agent"]!=rec["arms"][arm]["decision"]["agent"]))
        for group in ("Algorithm-Generated","Hand-Crafted"):
            select=[r for r in rows if r["group"]==group]
            refdir,={Path(source[r["case"]]["source"]).parent for r in select}
            subset={r["filename"]:decoded[r["case"]] for r in select if decoded[r["case"]]}
            with redirect_stdout(io.StringIO()):
                rates=official.evaluate_accuracy(subset,str(refdir),len(select))
            assert [round(v*len(select)/100) for v in rates]==[sum(data[r["case"]]["arms"][arm][k] for r in select) for k in ("actor","step")]
    assert all(all(r["arms"][baseline][k]==prior[cid][k] for k in ("actor","step","joint")) for cid,r in data.items())
    split={"all":list(data.values())}
    for field,values in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted"))):
        split.update({k:[r for r in data.values() if r[field]==k] for k in values})
    summary={}
    for group,items in split.items():
        counts={a:{k:sum(r["arms"][a][k] for r in items) for k in ("actor","step","joint","changed","actor_changed")} for a in arms}
        summary[group]=dict(n=len(items),arms=counts,primary_vs={a:pairs(items,primary,a) for a in arms if a!=primary},
                            vs_parent={a:pairs(items,a,baseline) for a in arms if a!=baseline})
    return data,gold,official,pin,summary


def coverage(rows,records,official,gold,data):
    groups={}
    for r in records:
        web=r["proof"]["browser"]
        options=[*web["direct"],*web["repeated"],*([web["ranked"]] if web["ranked"] else []),*r["proof"]["material"]["candidates"]]
        groups[r["case"]]=list(dict.fromkeys((v["agent"],v["step"]) for v in options))
    max_options=max(map(len,groups.values()),default=0)
    hits=Counter()
    with tempfile.TemporaryDirectory(dir=s.OUT) as scratch:
        for i in range(max_options):
            candidates={k:dict(agent=v[i][0],step=v[i][1]) if i<len(v) else None for k,v in groups.items()}
            decoded=exported(official,Path(scratch),str(i),rows,candidates)
            for cid,p in decoded.items():
                who,step=gold[cid]
                if (p.get("predicted_agent"),p.get("predicted_step"))==(who,step):
                    hits[cid]+=1
    for cid,record in data.items():
        record.update(proposed_pairs=len(groups[cid]),correct_pair_present=bool(hits[cid]))
    return dict(cases_with_any_evidence=sum(bool(v) for v in groups.values()),
                cases_with_correct_pair=sum(bool(hits[c]) for c in groups),parent_misses_covered=sum(
                    bool(hits[c]) and not r["arms"]["control"]["joint"] for c,r in data.items()),
                after_score_only=True)


def main():
    rows=s.verify()
    assert all(s.sha(s.OUT/n)==v for n,v in s.load(s.OUT/"PREDICTIONS_FROZEN.json").items())
    audit=s.load(s.OUT/"AUDIT.json")
    assert audit["passed"] and audit["independent_single_arm_entries"]==184 and audit["predictions_sha256"]==s.sha(s.OUT/"PREDICTIONS.json")
    records=s.load(s.OUT/"PREDICTIONS.json")
    data,gold,official,pin,summary=benchmark(s.OUT,rows,records,s.entry.ARMS,"full","control")
    diag=coverage(rows,records,official,gold,data)
    report=dict(passed=True,summary=summary,coverage=diag,per_case=list(data.values()),
                official_scorer_sha256=pin,audit_sha256=s.sha(s.OUT/"AUDIT.json"),predictions_sha256=audit["predictions_sha256"])
    s.save(s.OUT/"SCORES.json",report)
    s.save(s.OUT/"DONE.json",dict(passed=True,score_sha256=s.sha(s.OUT/"SCORES.json"),audit_sha256=report["audit_sha256"]))
    print(json.dumps(dict(arms=summary["all"]["arms"],paired=summary["all"]["primary_vs"]["control"],coverage=diag)))


if __name__=="__main__":
    main()
