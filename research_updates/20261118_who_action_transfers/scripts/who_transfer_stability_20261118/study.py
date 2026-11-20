"""Registered single-term deletion test of the two-channel operation retrieval policy."""
import argparse
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_transfer_retrieval_20261118"))
import experiment as x
from selective_worktree_rules import transfer_stability as rule

p,B,native,load,save,sha=x.p,x.B,x.native,x.load,x.save,x.sha
OUT=B.PROJECT/"runs/who_transfer_stability184_20261118_01"


def code():
    paths=(Path(__file__),Path(rule.__file__),B.WORKTREE/"tests/test_transfer_stability.py")
    return {f.relative_to(B.PROJECT).as_posix():sha(f) for f in paths}


def prepare():
    rows=x.cohort()
    done=load(x.OUT/"DONE.json")
    assert done["passed"] and done["score_sha256"]==sha(x.OUT/"SCORES.json")
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/"PROTOCOL.json",dict(n=len(rows),code=code(),arms=list(rule.ARMS),prior=sha(x.OUT/"PROTOCOL.json"),
        previous_score=done["score_sha256"],cohort=sha(p.COHORT),
        hypothesis="On previously inspected historical development results, one two-channel change fixed a worker episode "
                   "and another lost a previously correct program. Test lexical fragility on all184 before scoring again. "
                   "No cutoff selected between their margins, no dataset-specific routing, no use of annotations in inference.",
        intervention="Start from the fixed two-channel agreement policy. For each provisional change, independently delete "
                     "each distinct discriminating query term in each view, rerank all operations of the actor with the original "
                     "within-case index, and require agreement with the initial episode in every deletion. Ties and insufficient "
                     "evidence veto. Ablate the deletion test per view; agreement matches the frozen unfiltered policy. "
                     "Do not apply the unrelated cross-view proxy calibration or change the modeled actor.",
        primary="both_stable vs control on all184; regenerate actual native baseline, source registrations and ledger. "
                "Disclose prior score exposure. No fresh sampling or generalization claim."))
    save(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def cohort():
    q=load(OUT/"PROTOCOL.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"] and q["code"]==code()
    assert q["prior"]==sha(x.OUT/"PROTOCOL.json") and q["previous_score"]==sha(x.OUT/"SCORES.json") and q["cohort"]==sha(p.COHORT)
    return x.cohort()


def decide(cid,public,seed,baseline,arms):
    d=baseline["decision"]
    family,opts,checks=None,{},None
    if d and seed and d=={k:seed[k] for k in ("agent","step")}:
        family,opts,checks=rule.inspect(public["history"],seed,x.observed(public))
    result={}
    registered=None
    for a in arms:
        chosen=rule.choose(a,opts,checks)
        value,status,cite=d,"parent",None
        if chosen:
            if registered is None:
                registered=p.entry.commit(cid,public,seed,chosen)
            alternative,status,cite=registered
            value=alternative or d
        result[a]=dict(decision=value,status=status,citation=cite)
    return dict(family=family,options=opts,deletions=checks,arms=result)


def run_case(cid,public,seed,folder,transport):
    prior=p.entry.parent.run_case(cid,public,seed,folder,transport)
    return decide(cid,public,seed,prior,["both_stable"])["arms"]["both_stable"]


def run(audit):
    rows=cohort()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
        old=load(OUT/"PREDICTIONS.json")
    else:
        (OUT/"STARTED").open("x").close()
    prev=load(x.OUT/"PREDICTIONS.json")
    seen=[]
    with ExitStack() as g,tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for k in ("connect","connect_ex"):
            g.enter_context(patch.object(socket.socket,k,side_effect=AssertionError("Offline source replay")))
        archive=B.Archive()
        for i,(r,v) in enumerate(zip(rows,prev,strict=True)):
            cid=r["case"]
            assert cid==v["case"]
            public,seed,cost=archive.seed(r)
            p.shown_to_seed(r,public,archive.seeds[cid])
            gate=p.Gate(archive,cid,False)
            base=p.entry.parent.run_case(cid,public,seed,Path(scratch)/cid,gate)
            ans=decide(cid,public,seed,base,rule.ARMS)
            assert base==v["base"] and cost==v["seed_charge"] and gate.charges==v["charges"]
            assert ans["arms"]["agreement"]==v["arms"]["fixed_agreement"]
            rec=dict(case=cid,group=r["group"],phase=r["phase"],base=base,charges=gate.charges,seed_charge=cost,**ans)
            if audit:
                gate2=p.Gate(archive,cid,False)
                assert run_case(cid,public,seed,Path(scratch)/(cid+"-single"),gate2)==ans["arms"]["both_stable"]
                assert gate2.charges==gate.charges and old[i]==rec
            seen.append(rec)
    info=dict(n=len(seen),changes={a:sum(r["arms"][a]["status"]=="committed" for r in seen) for a in rule.ARMS},
              deletion_rankings=sum(v["tested"] for r in seen if r["deletions"] for v in r["deletions"].values()))
    if audit:
        save(OUT/"AUDIT.json",dict(passed=True,**info,verified_single_case_entry=184,matched_parent_ledgers=184,
            matched_unfiltered_decisions=184,protocol_sha256=sha(OUT/"PROTOCOL.json"),predictions_sha256=sha(OUT/"PREDICTIONS.json"),
            logical_calls=sum(1+len(r["charges"]) for r in seen),
            logical_tokens=sum(r["seed_charge"]["tokens"]+sum(v["tokens"] for v in r["charges"]) for r in seen),
            new_paid_calls=0,new_spend_cny=0,historical_billed_cny=None))
    else:
        save(OUT/"PREDICTIONS.json",seen)
        save(OUT/"PREDICTIONS_FROZEN.json",{n:sha(OUT/n) for n in ("PROTOCOL.json","PREDICTIONS.json")})
    print(json.dumps(info))


def score():
    rows=cohort()
    audit=load(OUT/"AUDIT.json")
    assert audit["passed"] and audit["verified_single_case_entry"]==184 and audit["predictions_sha256"]==sha(OUT/"PREDICTIONS.json")
    assert all(sha(OUT/k)==v for k,v in load(OUT/"PREDICTIONS_FROZEN.json").items())
    records=load(OUT/"PREDICTIONS.json")
    parser_path=B.ARCHIVE/"runs/who_indexed_full184_20261116_01/code_snapshot/evaluate.py"
    assert sha(parser_path)==load(x.OUT/"SCORES.json")["official_scorer"]
    spec=importlib.util.spec_from_file_location("stability_official_scorer",parser_path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    source={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    measured={}
    for r,v in zip(rows,records,strict=True):
        cid=r["case"]
        assert v["case"]==cid and sha(source[cid]["source"])==source[cid]["source_sha256"]
        measured[cid]=dict(case=cid,group=r["group"],phase=r["phase"],arms={})
    for a in rule.ARMS:
        for group in ("Algorithm-Generated","Hand-Crafted"):
            selected=[(r,v) for r,v in zip(rows,records,strict=True) if r["group"]==group]
            lines=[]
            for r,v in selected:
                d=v["arms"][a]["decision"]
                if d:
                    lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            export=OUT/f"OFFICIAL_{a}_{group}.txt"
            export.write_bytes("\n".join(lines).encode("utf-8"))
            with redirect_stdout(io.StringIO()):
                predictions=parser.read_predictions(str(export))
            refdir,={Path(source[r["case"]]["source"]).parent for r,v in selected}
            for r,v in selected:
                cid=r["case"]
                who,when=parser.read_actual_data(source[cid]["source"])
                assert who is not None and when is not None
                ans=predictions.get(r["filename"],{})
                agent,step=ans.get("predicted_agent")==who,ans.get("predicted_step")==when
                measured[cid]["arms"][a]=dict(actor=agent,step=step,joint=agent and step,changed=v["arms"][a]["status"]=="committed")
            with redirect_stdout(io.StringIO()):
                rates=parser.evaluate_accuracy(predictions,str(refdir),len(selected))
            for k,rate in zip(("actor","step"),rates,strict=True):
                assert round(rate*len(selected)/100)==sum(measured[r["case"]]["arms"][a][k] for r,_ in selected)
    prior=load(x.OUT/"SCORES.json")["per_case"]
    for r in prior:
        for old,new in (("control","control"),("fixed_agreement","agreement")):
            assert r["arms"][old]==measured[r["case"]]["arms"][new]
    items=list(measured.values())
    split={"all":items}
    for field,keys in (("phase",("calibration","evaluation")),("group",("Algorithm-Generated","Hand-Crafted"))):
        split.update({key:[r for r in items if r[field]==key] for key in keys})
    metrics={}
    for group,values in split.items():
        arms={a:{k:sum(v["arms"][a][k] for v in values) for k in ("actor","step","joint","changed")} for a in rule.ARMS}
        pairs={}
        for a in rule.ARMS[1:]:
            wins=[v["case"] for v in values if v["arms"]["both_stable"]["joint"] and not v["arms"][a]["joint"]]
            losses=[v["case"] for v in values if not v["arms"]["both_stable"]["joint"] and v["arms"][a]["joint"]]
            n=len(wins)+len(losses)
            pv=min(1.,2*sum(x.comb(n,j) for j in range(min(len(wins),len(losses))+1))/2**n)
            pairs[a]=dict(wins=wins,losses=losses,ties=len(values)-n,exact_p=pv)
        metrics[group]=dict(n=len(values),arms=arms,paired=pairs)
    save(OUT/"SCORES.json",dict(passed=True,summary=metrics,per_case=items,official_scorer_sha256=sha(parser_path),
                                predictions_sha256=audit["predictions_sha256"],audit_sha256=sha(OUT/"AUDIT.json")))
    save(OUT/"DONE.json",dict(passed=True,score_sha256=sha(OUT/"SCORES.json"),audit_sha256=sha(OUT/"AUDIT.json")))
    print(json.dumps(metrics["all"]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","predict","audit","score"))
    mode=ap.parse_args().phase
    if mode=="prepare":
        prepare()
    elif mode=="score":
        score()
    else:
        run(mode=="audit")
