"""Compare competing episodes by an actual distinguishing term on each source field."""
import argparse
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from math import comb
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_transfer_retrieval_20261118"))
import experiment as x
from selective_worktree_rules import distinguishing_actions as rule

p,B,native,load,save,sha=x.p,x.B,x.native,x.load,x.save,x.sha
OUT=B.PROJECT/"runs/who_distinguishing_actions184_20261118_01"
STABLE=B.PROJECT/"runs/who_transfer_stability184_20261118_01"


def code():
    return {v.relative_to(B.PROJECT).as_posix():sha(v) for v in
            (Path(__file__),Path(rule.__file__),B.WORKTREE/"tests/test_distinguishing_actions.py")}


def prepare():
    assert load(STABLE/"DONE.json")["score_sha256"]==sha(STABLE/"SCORES.json")
    assert len(x.cohort())==184
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(code=code(),n=184,arms=list(rule.ARMS),previous=sha(STABLE/"SCORES.json"),
        parent_protocol=sha(x.OUT/"PROTOCOL.json"),parent_predictions=sha(x.OUT/"PREDICTIONS.json"),cohort=sha(p.COHORT),
        rationale="A model's explanation may match the same vocabulary on several operations. The nominal winner can then "
                  "be decided by frequency or length even if removing individual words preserves the rank. This hypothesis "
                  "was motivated by two observed differences on the same public development cohort before this study.",
        design="For every proposed fixed two-channel switch, every other eligible operation of the same actor must be "
               "distinguishable from the winner by a query term that scored on the winning field and occurs nowhere in "
               "the entire competing field. Check owned action and observed counterpart independently. Different rivals may "
               "require different terms. Store the actual offsets and digests on the diagnostic clause and original field. "
               "No empirical margin threshold or benchmark-label-based routing. Keep the parent on any veto. No change of actor.",
        comparison="Two certificates, only owned action, only observed counterpart, unfiltered agreement, unchanged parent. "
                   "Full184 including invalid seeds. Re-create native runs and exact per-case ledgers; score only sealed "
                   "predictions on official parser. These are repeated development trials and not fresh independent draws."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def cohort():
    q=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and q["code"]==code()
    assert q["previous"]==sha(STABLE/"SCORES.json") and q["parent_protocol"]==sha(x.OUT/"PROTOCOL.json")
    assert q["parent_predictions"]==sha(x.OUT/"PREDICTIONS.json") and q["cohort"]==sha(p.COHORT)
    return x.cohort()


def apply(cid,public,seed,baseline,arms):
    cur=baseline["decision"]
    family, offers, checks=None,{},None
    if cur and seed and cur=={k:seed[k] for k in ("agent","step")}:
        family,offers,checks=rule.inspect(public["history"],seed,x.observed(public))
    decisions={}
    receipt=None
    for a in arms:
        choice=rule.choose(a,offers,checks)
        value,status,citation=cur,"parent",None
        if choice:
            if receipt is None:
                receipt=p.entry.commit(cid,public,seed,choice)
            proposed,status,citation=receipt
            value=proposed or cur
        decisions[a]=dict(decision=value,status=status,citation=citation)
    return dict(family=family, offers=offers, certificates=checks, arms=decisions)


def run_case(cid,public,seed,scratch,transport):
    base=p.entry.parent.run_case(cid,public,seed,scratch,transport)
    return apply(cid,public,seed,base,["two_certificates"])["arms"]["two_certificates"]


def check_proofs(public,seed,record):
    if not record["certificates"]:
        return 0
    episodes=x.observed(public)[seed["agent"],record["family"]]
    chosen=record["offers"]["own"]
    selection,=[e for e in episodes if e.chain.shape()==chosen["chain"]]
    steps=[e.chain.delivery if record["family"]=="delegation_author" and chosen["step"]==selection.chain.delivery
           else e.step for e in episodes]
    claim,_=p.rule.diagnostic(seed["reason"])
    checked=0
    for side,cert in record["certificates"].items():
        values={step:getattr(e,side) for step,e in zip(steps,episodes,strict=True)}
        text=values.pop(chosen["step"])
        assert rule.digest(text)==cert["selected_field_sha256"] and set(values)=={r["rival"] for r in cert["rivals"]}
        assert cert["passed"]==all(r["distinguishing"] is not None for r in cert["rivals"])
        for r in cert["rivals"]:
            rival=values[r["rival"]]
            assert rule.digest(rival)==r["comparison_field_sha256"]
            w=r["distinguishing"]
            if w:
                l,b=w["field_span"]
                q,z=w["query_span"]
                token=text[l:b].casefold()
                assert token==claim[q:z].casefold() and rule.digest(token)==w["term"]
                assert rule.digest(text[l:b])==w["field_quote_sha256"]
                assert all(m.group().casefold()!=token for m in x.rule.WORD.finditer(rival))
                checked+=1
    return checked


def run(audit):
    rows=cohort()
    prev=load(x.OUT/"PREDICTIONS.json")
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        old=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    all_rows=[]
    checked=0
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for k in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,k,side_effect=AssertionError("Offline verification")))
        archive=B.Archive()
        for i,(r,v) in enumerate(zip(rows,prev,strict=True)):
            cid=r["case"]
            assert v["case"]==cid
            public,seed,fee=archive.seed(r)
            p.shown_to_seed(r,public,archive.seeds[cid])
            gate=p.Gate(archive,cid,False)
            base=p.entry.parent.run_case(cid,public,seed,Path(scratch)/cid,gate)
            assert base==v["base"] and fee==v["seed_charge"] and gate.charges==v["charges"]
            result=apply(cid,public,seed,base,rule.ARMS)
            assert result["arms"]["agreement"]==v["arms"]["fixed_agreement"]
            rec=dict(case=cid, group=r["group"], phase=r["phase"], seed_charge=fee, charges=gate.charges, base=base, **result)
            if audit:
                other=p.Gate(archive,cid,False)
                assert run_case(cid,public,seed,Path(scratch)/(cid+"-single"),other)==rec["arms"]["two_certificates"]
                assert other.charges==gate.charges and rec==old[i]
                checked+=check_proofs(public,seed,rec)
            all_rows.append(rec)
    info=dict(n=len(rows),changes={a:sum(r["arms"][a]["status"]=="committed" for r in all_rows) for a in rule.ARMS})
    if audit:
        save(OUT/"AUDIT.json",dict(passed=True, **info, exact_parent_ledgers=184, independent_single_case_entry=184,
             verified_distinguishing_spans=checked, protocol_sha256=sha(OUT/"PROTOCOL.json"), predictions_sha256=sha(OUT/"PREDICTIONS.json"),
             logical_calls=sum(1+len(r["charges"]) for r in all_rows),
             logical_tokens=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in all_rows),
             physical_new_calls=0,new_spend_cny=0,historical_billed_cny=None))
    else:
        save(OUT/"PREDICTIONS.json",all_rows)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json")})
    print(json.dumps(dict(**info,checked=checked)))


def score():
    rows=cohort()
    assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["independent_single_case_entry"]==184 and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    records=load(OUT/"PREDICTIONS.json")
    parser_path=B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert sha(parser_path)==load(x.OUT/"SCORES.json")["official_scorer"]
    spec=importlib.util.spec_from_file_location("distinguishing_action_scorer",parser_path)
    official=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    refs={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    data={}
    for r,v in zip(rows,records,strict=True):
        cid=r["case"]
        assert v["case"]==cid and sha(refs[cid]["source"])==refs[cid]["source_sha256"]
        data[cid]=dict(case=cid,group=r["group"],phase=r["phase"],arms={})
    for a in rule.ARMS:
        for group in ("Algorithm-Generated","Hand-Crafted"):
            sel=[(r,v) for r,v in zip(rows,records,strict=True) if r["group"]==group]
            lines=[]
            for r,v in sel:
                d=v["arms"][a]["decision"]
                if d:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            file=OUT/f"OFFICIAL_{a}_{group}.txt"
            file.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                got=official.read_predictions(str(file))
            refdir,={Path(refs[r["case"]]["source"]).parent for r,_ in sel}
            for r,v in sel:
                cid=r["case"]
                who,when=official.read_actual_data(refs[cid]["source"])
                assert None not in (who,when)
                pred=got.get(r["filename"],{})
                actor,step=pred.get("predicted_agent")==who,pred.get("predicted_step")==when
                data[cid]["arms"][a]=dict(actor=actor,step=step,joint=actor and step,changed=v["arms"][a]["status"]=="committed")
            with redirect_stdout(io.StringIO()):
                rates=official.evaluate_accuracy(got,str(refdir),len(sel))
            assert [round(v*len(sel)/100) for v in rates]==[sum(data[r["case"]]["arms"][a][k] for r,_ in sel) for k in ("actor","step")]
    for r in load(x.OUT/"SCORES.json")["per_case"]:
        for old,new in (("control","control"),("fixed_agreement","agreement")):
            assert r["arms"][old]==data[r["case"]]["arms"][new]
    groups={"all":list(data.values())}
    for fld,keys in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted"))):
        groups.update({k:[r for r in data.values() if r[fld]==k] for k in keys})
    summary={}
    for group,items in groups.items():
        arms={a:{k:sum(r["arms"][a][k] for r in items) for k in ("actor","step","joint","changed")} for a in rule.ARMS}
        paired={}
        for a in rule.ARMS[1:]:
            wins=[r["case"] for r in items if r["arms"]["two_certificates"]["joint"] and not r["arms"][a]["joint"]]
            losses=[r["case"] for r in items if r["arms"][a]["joint"] and not r["arms"]["two_certificates"]["joint"]]
            n=len(wins)+len(losses)
            pv=min(1.,2*sum(comb(n,j) for j in range(min(len(wins),len(losses))+1))/2**n)
            paired[a]=dict(wins=wins,losses=losses,ties=len(items)-n,exact_p=pv)
        summary[group]=dict(n=len(items),arms=arms,paired=paired)
    save(OUT/"SCORES.json",dict(passed=True,summary=summary,per_case=list(data.values()),audit_sha256=sha(OUT/"AUDIT.json"),
                                 predictions_sha256=audit["predictions_sha256"],official_scorer_sha256=sha(parser_path)))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print(json.dumps(summary["all"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","predict","audit","score"))
    stage=parser.parse_args().stage
    if stage=="prepare":
        prepare()
    elif stage=="score":
        score()
    else:
        run(stage=="audit")
