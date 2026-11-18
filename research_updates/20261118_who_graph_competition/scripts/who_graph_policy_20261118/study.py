"""Train one routing and graph-admission policy on historical model feedback, then freeze it."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
GRAPH=HERE.parent/"who_graph_competition_20261118"
sys.path.append(str(GRAPH))
spec=importlib.util.spec_from_file_location("policy_graph_experiment", GRAPH/"study.py")
G=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=G
spec.loader.exec_module(G)
h,B,N,native=G.h,G.B,G.N,G.native
load,save,sha=G.load,G.save,G.sha
policy=importlib.import_module(N.rules_pkg.__name__+".graph_strategy")
OUT=B.PROJECT/"runs/who_graph_policy184_20261118_01"
ARMS=("full","without_planner","without_component","without_local_competition","without_both","fixed_compact","fixed_graph")


def code_pins():
    paths=[*HERE.glob("*.py"),Path(policy.__file__),B.WORKTREE/"tests/test_graph_strategy.py"]
    return {p.relative_to(B.PROJECT).as_posix():sha(p) for p in paths}


def ordered():
    source={r["case"]:r for r in G.verify(G.OUT)}
    split=load(B.ROUTER/"PUBLIC_COHORT.json")
    rows=[source[r["case"]] for r in split]
    assert [r["phase"] for r in rows]==["calibration"]*48+["evaluation"]*136
    assert all(all(rows[i][k]==v for k,v in r.items()) for i,r in enumerate(split))
    return rows


def prepare(out):
    rows=ordered()
    assert out.is_relative_to(B.PROJECT/"runs")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"PUBLIC_COHORT.json",rows)
    protocol=dict(n=184,train=48,evaluation=136,code=code_pins(),graph_code=G.code_pins(),
        cohort=sha(out/"PUBLIC_COHORT.json"),graph_seal=sha(G.OUT/"PREDICTIONS_FROZEN.json"),
        compact_seal=sha(B.DEFAULT/"PREDICTIONS_FROZEN.json"),arms=list(ARMS),
        question="Can a learned planner select between the capped three-stage graph and compact terminal review using a common source-grounded external feedback signal? Evaluation Joint and independent removals on136 are primary.",
        route_context="Before any post-seed request, inspect whether a distinctive numeric/file/identifier literal occurs on different nonduplicate lines in the initial hypothesized step. Static route is graph when repeated, compact otherwise. During the48 calibration examples alternate the two routes separately within each context, starting with the static route. Only the deployed route supplies evidence or reward.",
        feedback="After the training decision is fixed, issue the original separate full-trajectory indexed nomination with no candidate shown, if its individual reservation is at most200000. Accept as a fallible training witness only an exactly registered agent/step and an original action quote/identifier/specific phrase in that step from its own explanation. No task attribution label is used. A complete valid different nomination is a disagreement, not a ground-truth loss.",
        planner="For each route and context estimate probability of matching a registered training witness with a Beta(1,1) prior. If both routes have at least two witnessed training decisions choose the larger posterior mean, keeping the static route on ties. Never update on the136 evaluation rows.",
        component="During graph trials only, compare unique source-graph candidate against its rival when the independent witness names either of them. Separate source-order-dependent verdicts from other proofs. Net two or more contradictions suppress graph-based selection in that category and retain the seed. No removal changes the frozen training experience.",
        local="without_local_competition uses the matched independent proposition review at the original compact trigger or the challenger-only graph path on the graph route. Other removals disable the learned router or graph admission. All variants share identical first48 exploration and its actual training costs. fixed_compact and fixed_graph deploy a single engine on all136 with the same calibration prefix.",
        budgets="Deployment is at most3 post-seed calls and200000 tokens under both native engines. Compact max output2048; archived graph Reader max4096; report differing actual usage. Training can spend one extra separately metered blind feedback request per example in every arm. No feedback call on evaluation. The all184 compact historical control is the original unfitted route without this training expense.",
        score="Report paired wins/losses, calibration and evaluation joint, held-out route counts, controller changes, honest cost, and the post-hoc upper bound for selecting between the two actual frozen engines on exactly the same 136 rows. Prior project-wide exposure; no new physical API calls.")
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",dict(sha256=sha(out/"PROTOCOL.json")))


def verify(out):
    p=load(out/"PROTOCOL.json")
    assert p["code"]==code_pins() and p["graph_code"]==G.code_pins()
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["graph_seal"]==sha(G.OUT/"PREDICTIONS_FROZEN.json") and p["compact_seal"]==sha(B.DEFAULT/"PREDICTIONS_FROZEN.json")
    rows=ordered()
    assert p["cohort"]==sha(out/"PUBLIC_COHORT.json") and rows==load(out/"PUBLIC_COHORT.json")
    return rows


def identity(parsed):
    if not parsed:
        return None
    return dict(agent=parsed["predicted_agent"],step=int(parsed["predicted_step"]))


def feedback(a,row,public,seed):
    if row["invalid_frozen_seed"]:
        return dict(status="invalid_seed",target=None,charge=None)
    _,_,_,cards=native.bootstrap(row["case"],public,seed)
    request=a.indexed.request(row,public)
    if request[1]>200000:
        return dict(status="feedback_budget",target=None,charge=None)
    target,reason,status,fee=a.indexed.receive(row,request,cards)
    proof=None
    if target:
        step=target["step"]
        proof=N.rules.witness(public["history"][step]["content"],reason)
        status="grounded" if proof else "no_action_quote"
    return dict(status=status,target=target if proof else None,proof=proof,charge=fee)


def syntax(a,seed,row):
    return a.api.parse_answer(seed,row["filename"])[0]


def options(state,bucket,training):
    result={}
    for arm in ARMS:
        if training:
            result[arm]=dict(engine=policy.route(state,bucket,training=True),contrast=True,experience=False)
            continue
        if arm.startswith("fixed_"):
            engine=arm.removeprefix("fixed_")
        else:
            engine=policy.route(state,bucket,learn=arm not in ("without_planner","without_both"))
        result[arm]=dict(engine=engine,contrast=arm!="without_local_competition",
                         experience=arm not in ("without_component","without_both","fixed_graph","fixed_compact"))
    return result


class Engines:
    def __init__(self,a):
        self.a=a
        self.plans={r["case"]:r["plan"] for r in load(B.DEFAULT/"PLANS.json")}

    def compact(self,row,public,seed,folder,contrast):
        name="terminal_routed" if contrast else "without_local_review"
        result=B.solve(self.a.seeds,folder,row,public,seed,name,self.plans[row["case"]])
        decision=G.parsed_candidate(self.a,result["decision"],row["filename"])
        return dict(parsed=decision,charges=result["charges"],review=result["head"],status=result["status"])

    def graph(self,row,public,seed):
        fallback=syntax(self.a,seed,row)
        try:
            _,_,_,_,_,packet,raw,flat,_,charges=self.a.graph_inputs(row,capped=True)
        except h.AdmissionStopped as stop:
            return dict(charges=stop.charges,admission=stop.stage,kind=None,
                        outcomes={key:dict(parsed=fallback,side=None,chosen=None,rival=None) for key in ("local","one_sided")})
        full=h.rule.compare(packet,flat,raw)
        disabled=h.rule.compare(packet,flat,raw,within=False)
        one=h.rule.compare(packet,flat,raw,compete=False)
        views={}
        for arm,v in (("local",full),("one_sided",one)):
            parsed,_=G.selected(self.a,packet,v,public,seed,row,fallback)
            side=v["side"]
            candidates=packet["candidates"]
            rival=next((N.project(c) for k,c in candidates.items() if k!=side),None) if side else None
            views[arm]=dict(parsed=parsed,side=side,chosen=N.project(candidates[side]) if side else None,rival=rival)
        return dict(charges=charges,admission="complete",kind=policy.proof_kind(full,disabled),outcomes=views)

    def execute(self,row,public,seed,plan,state,scratch):
        compact={}
        graph=None
        arms={}
        for arm,cfg in plan.items():
            if cfg["engine"]=="compact":
                mode=cfg["contrast"]
                if mode not in compact:
                    compact[mode]=self.compact(row,public,seed,scratch/str(mode),mode)
                got=compact[mode]
                decision,charges=got["parsed"],got["charges"]
                veto=False
            else:
                if graph is None:
                    graph=self.graph(row,public,seed)
                view=graph["outcomes"]["local" if cfg["contrast"] else "one_sided"]
                veto=bool(cfg["experience"] and view["side"] and not policy.trust(state,graph["kind"]))
                decision=syntax(self.a,seed,row) if veto else view["parsed"]
                charges=graph["charges"]
            assert all(N.fits(charges[:i],c["reserve"]) and 0<c["tokens"]<=c["reserve"] for i,c in enumerate(charges))
            arms[arm]=dict(parsed=decision,charged=charges,engine=cfg["engine"],veto=veto)
        return arms,graph


def run(out,audit=False):
    rows=verify(out)
    if audit:
        pins=load(out/"PREDICTIONS_FROZEN.json")
        assert all(sha(out/n)==pin for n,pin in pins.items())
        previous=load(out/"PREDICTIONS.json")
    else:
        (out/"RUN_STARTED").touch(exist_ok=False)
    a=h.Archive()
    engines=Engines(a)
    state=policy.initial()
    trained=None
    results=[]
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for i,row in enumerate(rows):
            training=row["phase"]=="calibration"
            if not training and trained is None:
                assert i==48
                trained=deepcopy(state)
                assignment={}
                for later in rows[i:]:
                    _,pb,sd,_,_=a.source(later)
                    b=policy.context(pb["history"],sd)
                    assignment[later["case"]]=dict(bucket=b,arms=options(trained,b,False))
                frozen=dict(state=trained,calibration_n=i,reviewed_training_ids=[r["case"] for r in results],
                            assignments=assignment)
                if audit:
                    assert load(out/"TRAINED_POLICY.json")==frozen
                else:
                    save(out/"TRAINED_POLICY.json",frozen)
            _,pub,seed,seed_fee,_=a.source(row)
            bucket=policy.context(pub["history"],seed)
            plan=options(state,bucket,training)
            if not training:
                assert plan==assignment[row["case"]]["arms"] and state==trained
            before=native.digest(state)
            arms,graph=engines.execute(row,pub,seed,plan,state,Path(scratch)/row["case"])
            received=None
            if training:
                assert all(v==arms["full"] for v in arms.values())
                prediction=identity(arms["full"]["parsed"])
                # Freeze deployment output before the separate blind training response is opened.
                freeze=dict(case=row["case"],state=before,bucket=bucket,engine=plan["full"]["engine"],
                            prediction=prediction,charges=arms["full"]["charged"])
                file=out/"training"/row["case"]/"BEFORE_FEEDBACK.json"
                if audit:
                    assert load(file)==freeze
                else:
                    save(file,freeze)
                received=feedback(a,row,pub,seed)
                local=graph["outcomes"]["local"] if graph else {}
                policy.observe(state,bucket,plan["full"]["engine"],prediction,received["target"],
                               chosen=local.get("chosen"),competitor=local.get("rival"),kind=graph["kind"] if graph else None)
            else:
                assert state==trained
            record=dict(case=row["case"],phase=row["phase"],group=row["group"],bucket=bucket,seed_charge=seed_fee,
                        arms=arms,graph=graph,feedback=received,before=before,after=native.digest(state))
            if audit:
                assert record==previous[i],row["case"]
            results.append(record)
    if audit:
        audit_report=dict(passed=True,n=len(results),case_arms=len(results)*len(ARMS),frozen_evaluation_plans=136,
            prefeedback_seals=48,evaluation_state_updates=0,new_paid_calls=0,
            protocol_sha256=sha(out/"PROTOCOL.json"),predictions_sha256=sha(out/"PREDICTIONS.json"),
            trained_sha256=sha(out/"TRAINED_POLICY.json"),
            feedback_status=dict(Counter(r["feedback"]["status"] for r in results[:48])))
        save(out/"OFFLINE_AUDIT.json",audit_report)
        print(json.dumps(audit_report),flush=True)
    else:
        save(out/"PREDICTIONS.json",results)
        save(out/"PREDICTIONS_FROZEN.json",{n:sha(out/n) for n in ("PREDICTIONS.json","PROTOCOL.json","TRAINED_POLICY.json")})
        print(json.dumps(dict(sealed=len(results),trained=trained)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("prepare","run","audit"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    with ExitStack() as offline:
        for name in ("connect","connect_ex"):
            offline.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Offline study")))
        if args.phase=="prepare":
            prepare(args.out.resolve())
        else:
            run(args.out.resolve(),args.phase=="audit")
