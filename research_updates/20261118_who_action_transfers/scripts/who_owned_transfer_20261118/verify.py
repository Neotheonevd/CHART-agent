"""Seal the lean entry point independently and check every prediction, ledger and native citation."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import socket
import tempfile
from unittest.mock import patch

import deploy

x=deploy.x
p,B,load,save,sha=x.p,x.B,x.load,x.save,x.sha
OUT=B.PROJECT/"runs/who_owned_transfer184_20261118_01"
STUDY=B.PROJECT/"runs/who_distinguishing_actions184_20261118_01"


def main():
    expected=load(STUDY/"PREDICTIONS.json")
    audit=load(STUDY/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(STUDY/"PREDICTIONS.json")
    assert load(STUDY/"DONE.json")["score_sha256"]==sha(STUDY/"SCORES.json")
    rows=x.cohort()
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),rule="fixed two-view nomination, owned-action certificate only, native citation contains a distinguishing term",
         prior_predictions_sha256=audit["predictions_sha256"],public_cohort=sha(p.COHORT),
         code={v.relative_to(B.PROJECT).as_posix():sha(v) for v in (Path(deploy.__file__),Path(__file__),Path(deploy.cert.__file__))}))
    result=[]
    with ExitStack() as g,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for k in ("connect","connect_ex"):
            g.enter_context(patch.object(socket.socket,k,side_effect=AssertionError("Offline standalone verification")))
        archive=B.Archive()
        for r,v in zip(rows,expected,strict=True):
            cid=r["case"]
            assert cid==v["case"]
            public,seed,fee=archive.seed(r)
            gate=p.Gate(archive,cid,False)
            actual=deploy.run_case(cid,public,seed,Path(scratch)/cid,gate)
            original=v["arms"]["owned_certificate"]
            assert actual["decision"]==original["decision"] and actual["status"]==original["status"]
            assert actual["certificate"]==((v["certificates"] or {}).get("own"))
            assert fee==v["seed_charge"] and gate.charges==v["charges"]
            if actual["citation"]:
                c=actual["citation"]
                text=public["history"][c["step"]]["content"]
                l,b=c["distinguishing_span"]
                assert c["start"]<=l<b<=c["end"] and deploy.cert.digest(text[l:b])==c["raw_term_sha256"]
                assert deploy.cert.digest(text[c["start"]:c["end"]])==c["sha256"]
            result.append(dict(case=cid,**actual,seed_charge=fee,charges=gate.charges))
    save(OUT/"DECISIONS.json",result)
    save(OUT/"DECISIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","DECISIONS.json")})
    independent=load(STUDY/"SCORES.json")
    prior={r["case"]:r["arms"]["owned_certificate"] for r in independent["per_case"]}
    source={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    path=B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert sha(path)==independent["official_scorer_sha256"]
    spec=importlib.util.spec_from_file_location("single_owned_official",path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    hits={k:0 for k in ("actor","step","joint")}
    for group in ("Algorithm-Generated","Hand-Crafted"):
        selected=[(r,v) for r,v in zip(rows,result,strict=True) if r["group"]==group]
        lines=[]
        for r,v in selected:
            d=v["decision"]
            if d:
                lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
        out=OUT/f"OFFICIAL_{group}.txt"
        out.write_bytes("\n".join(lines).encode("utf-8"))
        with redirect_stdout(io.StringIO()):
            parsed=parser.read_predictions(str(out))
        for r,v in selected:
            cid=r["case"]
            assert sha(source[cid]["source"])==source[cid]["source_sha256"]
            who,when=parser.read_actual_data(source[cid]["source"])
            ans=parsed.get(r["filename"],{})
            values=dict(actor=ans.get("predicted_agent")==who,step=ans.get("predicted_step")==when)
            values["joint"]=values["actor"] and values["step"]
            assert all(prior[cid][k]==s for k,s in values.items())
            for k,hit in values.items():
                hits[k]+=hit
    report=dict(passed=True,n=len(result),counts=hits,registered_source_changes=sum(r["citation"] is not None for r in result),
         exact_owned_policy_outputs=184,exact_per_case_ledgers=184,checks_only_owned_field=True,
         logical_calls=sum(1+len(r["charges"]) for r in result),
         logical_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in result),
         physical_new_calls=0,new_spend_cny=0,historical_billed_cny=None,decisions_sha256=sha(OUT/"DECISIONS.json"),
         scorer_sha256=sha(path),reference_score_sha256=sha(STUDY/"SCORES.json"))
    save(OUT/"AUDIT.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
