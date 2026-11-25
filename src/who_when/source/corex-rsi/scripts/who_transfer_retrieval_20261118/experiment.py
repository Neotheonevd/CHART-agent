"""Calibrate localization on visible source–response pairs and score frozen public predictions."""
import argparse
from collections import Counter, defaultdict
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

HERE = Path(__file__).resolve().parent
previous = HERE.parent/"who_action_transfers_20261118"
sys.path.insert(0, str(previous))
spec = importlib.util.spec_from_file_location("frozen_transfer_study", previous/"study.py")
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)
from selective_worktree_rules import transfer_retrieval as rule

B, native, load, save, sha = p.B, p.native, p.load, p.save, p.sha
OUT = B.PROJECT/"runs/who_transfer_retrieval184_20261118_01"


def code():
    files=[Path(__file__),Path(rule.__file__),B.WORKTREE/"tests/test_transfer_retrieval.py"]
    return {f.relative_to(B.PROJECT).as_posix():sha(f) for f in files}


def prepare():
    rows=p.verify_protocol()
    assert len(rows)==184 and sum(r["phase"]=="calibration" for r in rows)==48
    assert load(p.OUT/"DONE.json")["audit"]==sha(p.OUT/"AUDIT.json")
    OUT.mkdir(parents=True,exist_ok=False)
    data=dict(code=code(), prior_protocol=sha(p.OUT/"PROTOCOL.json"), public_cohort=sha(p.COHORT), n=184,
        calibration=48, evaluation=136, arms=list(rule.ARMS), original_predictions=sha(p.CONTROL/"DECISIONS.json"),
        learning="On each of the first registered 48 calibration cases use all actual instruction/reply or program/output "
                 "pairs with at least two operations in the same actor and direction. Independently identify each owned "
                 "action from the opposite field, and vice versa, without coordinates or benchmark labels. Identical token "
                 "sequences across a pair are ineligible proxy queries. For each family, side and relative top margin "
                 "(high >=1/3), admit if at least three different cases and their equal-weight mean link recovery >=0.60. "
                 "Same-actor alternatives from the same case form hard negatives. Freeze the policy before evaluation.",
        inference="Reproduce the native selective terminal parent. For retained seeds, query the actor's operations with "
                  "the diagnosed action clause. Rank the operated field and the observed complementary field independently "
                  "by length-normalized within-trace BM25 after dropping terms shared by all candidates. Require distinct "
                  "top score, two overlapping terms or a numeric term. The calibrated arm requires both channels to agree "
                  "and both experience bins to be admitted. The fixed_agreement arm removes experience, owned_only removes "
                  "the complementary view, control returns the parent. All calibration cases use fixed admissibility without "
                  "training on themselves. Each revised step must retain the actor and pass the native source registrar.",
        outcomes="Freeze all184 predictions before independent replay and official scoring. Primary metric joint on all184. "
                 "Report calibration and evaluation separately. Held-out proxy matching is distinct from failure attribution. "
                 "This is historical public development and exact original provider accounting, with no new provider calls.")
    save(OUT/"PROTOCOL.json",data)
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def cohort():
    q=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert q["code"]==code() and q["prior_protocol"]==sha(p.OUT/"PROTOCOL.json")
    assert q["public_cohort"]==sha(p.COHORT) and q["original_predictions"]==sha(p.CONTROL/"DECISIONS.json")
    return p.verify_protocol()


def observed(public):
    h=public["history"]
    return rule.groups(h,p.rule.transfers(h))


def train(rows,archive):
    examples=[]
    for r in rows:
        if r["phase"]=="calibration":
            public,_,_=archive.seed(r)
            examples.append((r["case"],rule.feedback(observed(public))))
    assert len(examples)==48
    return dict(state=rule.learn(examples), observations=sum(len(v) for _,v in examples),
                examples_sha256=native.digest(examples), cases=[c for c,_ in examples])


def decide(cid,public,seed,base,experience,arms):
    current=base["decision"]
    family,opts=None,{}
    if current and seed and current=={k:seed[k] for k in ("agent","step")}:
        family,opts=rule.offers(public["history"],observed(public),seed)
    results={}
    committed={}
    for arm in arms:
        chosen=rule.select(arm,family,opts,experience)
        value,status,cite=current,"parent",None
        if chosen and chosen["step"]!=current["step"]:
            key=native.digest(chosen)
            if key not in committed:
                committed[key]=p.entry.commit(cid,public,seed,chosen)
            revised,status,cite=committed[key]
            value=revised or current
        results[arm]=dict(decision=value,status=status,citation=cite)
    return dict(family=family,offers=opts,arms=results)


def run_case(cid,public,seed,folder,transport,experience,arm="calibrated"):
    base=p.entry.parent.run_case(cid,public,seed,folder,transport)
    return decide(cid,public,seed,base,experience,[arm])["arms"][arm]


def predict(audit=False):
    rows=cohort()
    refs=load(p.CONTROL/"DECISIONS.json")
    records=[]
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        old=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    with ExitStack() as guard, tempfile.TemporaryDirectory(dir=OUT) as path:
        for k in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,k,side_effect=AssertionError("Offline experiment")))
        archive=B.Archive()
        experience=train(rows,archive)
        if not audit:
            save(OUT/"EXPERIENCE.json",experience)
        else:
            assert experience==load(OUT/"EXPERIENCE.json")
        for i,(r,ref) in enumerate(zip(rows,refs,strict=True)):
            cid=r["case"]
            assert ref["case"]==cid
            public,seed,cost=archive.seed(r)
            p.shown_to_seed(r,public,archive.seeds[cid])
            gate=p.Gate(archive,cid,False)
            base=p.entry.parent.run_case(cid,public,seed,Path(path)/cid,gate)
            assert ref["decision"]==base["decision"] and ref["charges"]==gate.charges and ref["seed_charge"]==cost
            state=None if r["phase"]=="calibration" else experience["state"]
            outcome=decide(cid,public,seed,base,state,rule.ARMS)
            rec=dict(case=cid,phase=r["phase"],group=r["group"],base=base,seed_charge=cost,charges=gate.charges,**outcome)
            if audit:
                again=p.Gate(archive,cid,False)
                assert run_case(cid,public,seed,Path(path)/(cid+"-entry"),again,state)==outcome["arms"]["calibrated"]
                assert again.charges==gate.charges and old[i]==rec
            records.append(rec)
    info=dict(n=len(records),changed={a:sum(r["arms"][a]["status"]=="committed" for r in records) for a in rule.ARMS},
              trained_proxy_observations=experience["observations"],admitted_cells=sum(v["admitted"] for v in experience["state"].values()))
    if audit:
        save(OUT/"AUDIT.json",dict(passed=True,**info,matched_source_ledgers=184,verified_single_case_entry=184,
             logical_calls=sum(1+len(r["charges"]) for r in records),
             logical_tokens=sum(r["seed_charge"]["tokens"]+sum(v["tokens"] for v in r["charges"]) for r in records),
             protocol_sha256=sha(OUT/"PROTOCOL.json"),experience_sha256=sha(OUT/"EXPERIENCE.json"),
             predictions_sha256=sha(OUT/"PREDICTIONS.json"),physical_new_calls=0,new_spend_cny=0,historical_billed_cny=None))
    else:
        save(OUT/"PREDICTIONS.json",records)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","EXPERIENCE.json","PREDICTIONS.json")})
    print(json.dumps(info))


def proxy(rows,state):
    archive=B.Archive()
    counts=defaultdict(Counter)
    for r in rows:
        if r["phase"]!="evaluation":
            continue
        public,_,_=archive.seed(r)
        for x in rule.feedback(observed(public)):
            cell=counts[x["family"]+"/"+x["side"]]
            cell["trials"]+=1
            if x["bin"] is None:
                continue
            cell["offered"]+=1
            cell["hit"]+=x["hit"]
            cell["random_expected_on_offered"]+=1/x["choices"]
            if state.get("/".join((x["family"],x["side"],x["bin"])),{}).get("admitted"):
                cell["admitted"]+=1
                cell["admitted_hit"]+=x["hit"]
    return dict(counts)


def summary(items):
    result={a:{field:sum(r["arms"][a][field] for r in items) for field in ("actor","step","joint","changed")} for a in rule.ARMS}
    pairs={}
    for a in rule.ARMS:
        if a=="calibrated":
            continue
        wins=[r["case"] for r in items if r["arms"]["calibrated"]["joint"] and not r["arms"][a]["joint"]]
        losses=[r["case"] for r in items if r["arms"][a]["joint"] and not r["arms"]["calibrated"]["joint"]]
        n=len(wins)+len(losses)
        pv=min(1.,sum(comb(n,j) for j in range(min(len(wins),len(losses))+1))*2/2**n)
        pairs[a]=dict(wins=wins,losses=losses,ties=len(items)-n,paired_exact_p=pv)
    return dict(n=len(items),arms=result,pairs=pairs)


def score():
    rows=cohort()
    assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json") and audit["verified_single_case_entry"]==184
    records=load(OUT/"PREDICTIONS.json")
    source={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    parser_path=B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert sha(parser_path)==load(p.OUT/"SCORES.json")["official_scorer_sha256"]
    spec=importlib.util.spec_from_file_location("transfer_retrieval_official",parser_path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    data={}
    for r,rec in zip(rows,records,strict=True):
        cid=r["case"]
        assert cid==rec["case"] and sha(source[cid]["source"])==source[cid]["source_sha256"]
        data[cid]=dict(case=cid,group=r["group"],phase=r["phase"],arms={})
    for arm in rule.ARMS:
        for group in ("Hand-Crafted","Algorithm-Generated"):
            selected=[(r,v) for r,v in zip(rows,records,strict=True) if r["group"]==group]
            lines=[]
            for r,v in selected:
                d=v["arms"][arm]["decision"]
                if d:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            out=OUT/f"OFFICIAL_{arm}_{group}.txt"
            out.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                parsed=parser.read_predictions(str(out))
            refdirs={Path(source[r["case"]]["source"]).parent for r,_ in selected}
            refdir,=refdirs
            for r,v in selected:
                cid=r["case"]
                who,when=parser.read_actual_data(source[cid]["source"])
                assert who is not None and when is not None
                ans=parsed.get(r["filename"],{})
                actor,step=ans.get("predicted_agent")==who,ans.get("predicted_step")==when
                data[cid]["arms"][arm]=dict(actor=actor,step=step,joint=actor and step,changed=v["arms"][arm]["status"]=="committed")
            with redirect_stdout(io.StringIO()):
                rates=parser.evaluate_accuracy(parsed,str(refdir),len(selected))
            for k,rate in zip(("actor","step"),rates,strict=True):
                assert round(rate*len(selected)/100)==sum(data[r["case"]]["arms"][arm][k] for r,_ in selected)
    prior=load(p.OUT/"SCORES.json")["per_case"]
    for r in prior:
        ref=r["arms"]["control"]
        assert data[r["case"]]["arms"]["control"]==dict(actor=ref["agent"],step=ref["step"],joint=ref["joint"],changed=False)
    measures=dict(all=summary(list(data.values())))
    for field,values in (("phase",("calibration","evaluation")),("group",("Hand-Crafted","Algorithm-Generated"))):
        measures.update({name:summary([r for r in data.values() if r[field]==name]) for name in values})
    proxy_scores=proxy(rows,load(OUT/"EXPERIENCE.json")["state"])
    result=dict(passed=True,summary=measures,heldout_proxy_link_retrieval=proxy_scores,per_case=list(data.values()),
                audit_sha256=sha(OUT/"AUDIT.json"),predictions_sha256=audit["predictions_sha256"],official_scorer=sha(parser_path))
    save(OUT/"SCORES.json",result)
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=result["audit_sha256"]))
    print(json.dumps(dict(all=measures["all"],evaluation=measures["evaluation"],proxy=proxy_scores)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","predict","audit","score"))
    action=cli.parse_args().phase
    if action=="prepare":
        prepare()
    elif action=="score":
        score()
    else:
        predict(action=="audit")
