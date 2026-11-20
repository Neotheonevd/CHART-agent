"""Deploy the unchanged structural route on every case and test spending unused graph slots."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("graph_deployment_policy",HERE.parent/"who_graph_policy_20261118/study.py")
P=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=P
spec.loader.exec_module(P)
G,h,B,N,native=P.G,P.h,P.B,P.N,P.native
save,load,sha=P.save,P.load,P.sha
OUT=B.PROJECT/"runs/who_graph_deployment184_20261118_01"
ARMS=("recover","static_graph","early_stop","without_within","without_local_competition","stop_at_trigger","compact")


def pins():
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in HERE.glob("*.py")}


def prepare(out):
    rows=G.verify(G.OUT)
    assert out.is_relative_to(B.PROJECT/"runs")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PUBLIC_COHORT.json",rows)
    protocol=dict(n=184,code=pins(),route_code=P.code_pins(),graph_code=G.code_pins(),cohort=sha(out/"PUBLIC_COHORT.json"),
        arms=list(ARMS),route_study=sha(P.OUT/"PREDICTIONS_FROZEN.json"),graph_study=sha(G.OUT/"PREDICTIONS_FROZEN.json"),
        design="Follow-up to the observed static-routing ablation. Use its exact repeated-literal rule, without any training or blind supervision, on all184 cases including the previous48. Freeze all184 route choices before opening any post-seed response. This is independent execution on exposed development data, not a held-out method selection.",
        static="Use the capped three-stage outcome graph on repeated-state cases; otherwise use compact terminal comparison. static_graph is the direct deployment of the exact preceding static rule.",
        primary="On a graph case, reserve the independent outcome Reader before using its response. If it cannot fit as first query, run compact with the untouched budget. If it yields no bound outcome, skip the graph proposer and factual Reader. Use the two remaining slots for numbered then original independent plaintext nominations. Challenge the seed only when both name the same source-registered pair, as distinct from the seed, and their explanation supplies a verified action excerpt. Stop early when the first agrees with the seed or is unregistered. Retain the seed whenever no admissible second view exists. With a bound outcome run the original capped graph, charging the outcome once.",
        controls="early_stop retains the seed when the independent outcome is absent, without buying the unused slots. stop_at_trigger retains the seed on every graph route and buys no post-seed requests there. without_within disables within-event edges on the primary graph route. without_local_competition removes the original compact/graph local competition, preserving identical conditional recovery. compact is the fixed original control.",
        resource="Every policy including recovery has maximum three post-seed calls and a 200000 known-plus-next-reservation budget. No training calls. Report actual charges, realized joint, gains and losses, and post-hoc overlap of the deployed methods. All signals are regenerated from their exact registered historical request and physical response.",
        new_api_calls=0)
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",dict(sha256=sha(out/"PROTOCOL.json")))


def verify(out):
    p=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"]==pins() and p["route_code"]==P.code_pins() and p["graph_code"]==G.code_pins()
    assert p["route_study"]==sha(P.OUT/"PREDICTIONS_FROZEN.json") and p["graph_study"]==sha(G.OUT/"PREDICTIONS_FROZEN.json")
    rows=G.verify(G.OUT)
    assert p["cohort"]==sha(out/"PUBLIC_COHORT.json") and rows==load(out/"PUBLIC_COHORT.json")
    return rows


def plan(out):
    rows=verify(out)
    a=h.Archive()
    result=[]
    for r in rows:
        pub,seed,fee=a.seeds.seed(r)
        bucket=P.policy.context(pub["history"],seed)
        route=P.policy.route(P.policy.initial(),bucket,learn=False)
        result.append(dict(case=r["case"],bucket=bucket,route=route,seed_charge=fee))
    assert not (out/"ROUTES.json").exists()
    save(out/"ROUTES.json",result)
    save(out/"ROUTES_FROZEN.json",dict(sha256=sha(out/"ROUTES.json"),protocol=sha(out/"PROTOCOL.json")))


def recover(a,plain,row,pub,seed,first):
    bound,history,_,cards=native.bootstrap(row["case"],pub,seed)
    fallback=P.syntax(a,seed,row)
    charges=[first]
    two=[]
    for source in (a.indexed,plain):
        request=source.request(row,pub)
        if not N.fits(charges,request[1]):
            return dict(parsed=fallback,charges=charges,status=source.view+"_budget",citation=None)
        target,reason,status,fee=source.receive(row,request,cards)
        charges.append(fee)
        if not target or target==N.project(seed):
            return dict(parsed=fallback,charges=charges,status=source.view+"_"+("same" if target else status),citation=None)
        two.append((target,reason))
    if two[0][0]!=two[1][0]:
        return dict(parsed=fallback,charges=charges,status="disagreement",citation=None)
    target=two[0][0]
    for _,reason in two:
        span=N.rules.witness(history[target["step"]]["content"],reason)
        if span:
            d,status,receipt=N.commit(bound,history,target,span,reason)
            assert status=="committed" and d==target
            return dict(parsed=G.parsed_candidate(a,d,row["filename"]),charges=charges,status="corroborated_action",citation=receipt)
    return dict(parsed=fallback,charges=charges,status="missing_action",citation=None)


def run(out,audit=False):
    rows=verify(out)
    assert load(out/"ROUTES_FROZEN.json")==dict(sha256=sha(out/"ROUTES.json"),protocol=sha(out/"PROTOCOL.json"))
    routes=load(out/"ROUTES.json")
    if audit:
        seals=load(out/"PREDICTIONS_FROZEN.json")
        assert all(sha(out/k)==v for k,v in seals.items())
        previous=load(out/"PREDICTIONS.json")
    else:
        (out/"RUN_STARTED").touch(exist_ok=False)
    a=h.Archive()
    engines=P.Engines(a)
    original=N.PlainArchive("original")
    records=[]
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for i,(r,routing) in enumerate(zip(rows,routes,strict=True)):
            cid=r["case"]
            folder,pub,seed,fee,out_req=a.source(r)
            fallback=P.syntax(a,seed,r)
            bucket=P.policy.context(pub["history"],seed)
            assert routing==dict(case=cid,seed_charge=fee,bucket=bucket,route=P.policy.route(P.policy.initial(),bucket,learn=False))
            src=Path(scratch)/cid
            c=engines.compact(r,pub,seed,src/"compact",True)
            compact=dict(parsed=c["parsed"],charges=c["charges"],status="compact",citation=None)
            stop=dict(parsed=fallback,charges=[],status="retain_seed",citation=None)
            arms={"compact":compact}
            recovery=None
            if routing["route"]=="compact":
                n=engines.compact(r,pub,seed,src/"separate",False)
                arms.update({k:compact for k in ARMS if k!="without_local_competition"})
                arms["without_local_competition"]=dict(parsed=n["parsed"],charges=n["charges"],status="compact_separate",citation=None)
            elif r["invalid_frozen_seed"]:
                arms.update({k:stop for k in ARMS if k!="compact"})
            else:
                _,reserve=a.prepare("outcome",out_req)
                if not N.fits([],reserve):
                    n=engines.compact(r,pub,seed,src/"separate_fallback",False)
                    arms.update(recover=compact,static_graph=stop,early_stop=compact,without_within=compact,
                                without_local_competition=dict(parsed=n["parsed"],charges=n["charges"],status="compact_separate",citation=None),
                                stop_at_trigger=stop)
                else:
                    raw_out,first=a.reply(folder,"outcome",out_req)
                    fixed=a.api.outcome(pub,raw_out)
                    # Record the decision to use the two remaining slots before the competing graph's counterfactual is evaluated.
                    if fixed is None:
                        recovery=recover(a,original,r,pub,seed,first)
                    try:
                        g=a.graph_inputs(r,capped=True)
                    except h.AdmissionStopped as halt:
                        assert halt.charges and halt.charges[0]==first
                        normal=strict=one=dict(parsed=fallback,charges=halt.charges,status=halt.stage+"_budget",citation=None)
                    else:
                        packet,raw,flat,charges=g[5],g[6],g[7],g[-1]
                        assert g[4]==fixed and charges[0]==first
                        def evaluate(**kwargs):
                            verdict=h.rule.compare(packet,flat,raw,**kwargs)
                            parsed,cite=G.selected(a,packet,verdict,pub,seed,r,fallback)
                            return dict(parsed=parsed,charges=charges,status=verdict["status"],citation=cite)
                        normal,strict,one=evaluate(),evaluate(within=False),evaluate(compete=False)
                    early=dict(parsed=fallback,charges=[first],status="no_observed_outcome",citation=None) if fixed is None else normal
                    if fixed is None:
                        assert normal["parsed"]==fallback
                    arms.update(recover=recovery or normal,static_graph=normal,early_stop=early,
                                without_within=recovery or strict,without_local_competition=recovery or one,stop_at_trigger=stop)
            assert set(arms)==set(ARMS)
            for arm in arms.values():
                charges=arm["charges"]
                assert all(N.fits(charges[:j],c["reserve"]) and 0<c["tokens"]<=c["reserve"] for j,c in enumerate(charges))
            record=dict(case=cid,phase=r["phase"],group=r["group"],bucket=bucket,route=routing["route"],seed_charge=fee,
                        recovery_status=(recovery or {}).get("status"), arms=arms)
            if audit:
                assert record==previous[i],cid
            records.append(record)
    if audit:
        proof=dict(passed=True,n=len(records),case_arms=len(records)*len(ARMS),routes=dict(Counter(r["route"] for r in records)),
            recovery=dict(Counter(r["recovery_status"] for r in records if r["recovery_status"])),
            planned_before_inference=184,new_paid_calls=0,protocol_sha256=sha(out/"PROTOCOL.json"),
            predictions_sha256=sha(out/"PREDICTIONS.json"),routes_sha256=sha(out/"ROUTES.json"))
        save(out/"OFFLINE_AUDIT.json",proof)
        print(json.dumps(proof),flush=True)
    else:
        save(out/"PREDICTIONS.json",records)
        save(out/"PREDICTIONS_FROZEN.json",{n:sha(out/n) for n in ("PROTOCOL.json","ROUTES_FROZEN.json","PREDICTIONS.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("prepare","plan","run","audit"))
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    with ExitStack() as offline:
        for name in ("connect","connect_ex"):
            offline.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Offline study")))
        {"prepare":prepare,"plan":plan,"run":run,"audit":lambda out:run(out,True)}[args.phase](args.out.resolve())
