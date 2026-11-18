"""Factorial evaluation of prior route learning and outcome-directed compact review."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


HERE = Path(__file__).resolve().parent
BASE = module("outcome_native_study", HERE.parent / "who_outcome_review_20261118/study.py")
old_folder = BASE.ARCHIVE / "src/who_evidence_routing_20261118"
sys.path.insert(0, str(old_folder))
R = module("original_source_route_study", old_folder / "study.py")
P, rule, native = R.P, BASE.rule, BASE.native
load, save, sha = BASE.load, BASE.save, BASE.sha
OUT = BASE.PROJECT / "runs/who_multistage_review184_20261118_01"
ARMS = ("full", "no_outcome_review", "no_planner_learning", "neither")


def code_pins():
    paths = [*HERE.glob("*.py"), *BASE.HERE.glob("*.py"), Path(rule.__file__)]
    return {p.relative_to(BASE.PROJECT).as_posix():sha(p) for p in paths}


def verified_inputs():
    cohort = BASE.verify(BASE.DEFAULT)
    for filename in ("PLANS", "PREDICTIONS"):
        assert sha(BASE.DEFAULT / (filename + ".json")) == load(BASE.DEFAULT / (filename + "_FROZEN.json"))["sha256"]
    assert load(BASE.DEFAULT / "DONE.json")["audit_sha256"] == sha(BASE.DEFAULT / "OFFLINE_AUDIT.json")
    _, prior, audit, _ = R.verify(R.OUT)
    for name, pin in load(R.OUT / "PREDICTIONS_FROZEN.json").items():
        assert sha(R.OUT / name) == pin
    assert {r["case"]:r for r in prior} == {r["case"]:r for r in cohort}
    return prior, audit


def prepare(out):
    rows, _ = verified_inputs()
    assert out.is_relative_to(BASE.PROJECT / "runs")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "PUBLIC_COHORT.json", rows)
    p = dict(code=code_pins(), source_router_code=R.code_pins(), n=184,
        cohort=sha(out/"PUBLIC_COHORT.json"), compact_protocol=sha(BASE.DEFAULT/"PROTOCOL.json"),
        compact_plans=sha(BASE.DEFAULT/"PLANS.json"), compact_predictions=sha(BASE.DEFAULT/"PREDICTIONS.json"),
        router_protocol=sha(R.OUT/"PROTOCOL.json"), router_policy=sha(R.OUT/"TRAINED_POLICY.json"),
        arms=list(ARMS), calibration=48, evaluation=136, official_labels_in_inference=False,
        primary="Evaluate full vs no_outcome_review and no_planner_learning on136 after training. Report all184, both groups, exact paired movements, resource use and the no-interaction baseline.",
        planner="Original label-free learning rule. Pair balanced choices on the first48, then freeze. Removed planner still explores identically on48 but defaults to compact for the remaining136.",
        component="Whenever the compact proposer is chosen, the outcome-review option routes to direct only on a verified terminal path. A wider proposer always ends with the original fact/ownership review. This staged policy is fixed irrespective of whether any additional archived responses happen to exist.",
        factorial="full enables learned and compact outcome review; no_outcome_review keeps learning; no_planner_learning keeps compact outcome review; neither removes both. Every arm goes through one proposer, two directed reads and one Reader and final Judger when available.",
        feedback="Only the chosen path's source-bound relation and handoff are observed after each calibration path. Controls can never update the learned state. Prediction labels and unchosen outcomes are excluded.",
        secondary="Generate exact direct-review requests on expanded routes whose Reader connects to the outcome. Measure coverage in the two historical direct-review arms for the unrestricted composite; do not substitute other replies or score incomplete paths.",
        limits=dict(model="deepseek-flash", thinking="disabled",temperature=0,
                    max_post_seed_calls=3,max_post_seed_tokens=200000,max_output_tokens=2048),
        cost="Shared historical responses, current network disabled. Unknown invoice amount.",
        previously_exposed_development=True, new_calls=0)
    save(out/"PROTOCOL.json",p)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})
    print(json.dumps(dict(prepared=True,n=len(rows),arms=len(ARMS))))


def verify(out):
    rows, audit = verified_inputs()
    p=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json") == load(out/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code"]==code_pins() and p["source_router_code"]==R.code_pins()
    assert p["compact_plans"]==sha(BASE.DEFAULT/"PLANS.json") and p["compact_predictions"]==sha(BASE.DEFAULT/"PREDICTIONS.json")
    assert p["router_protocol"]==sha(R.OUT/"PROTOCOL.json") and p["router_policy"]==sha(R.OUT/"TRAINED_POLICY.json")
    assert p["cohort"]==sha(out/"PUBLIC_COHORT.json") and rows==load(out/"PUBLIC_COHORT.json")
    return rows,audit


def alternatives(feature, state, training):
    def view(learned):
        if feature=="invalid_seed":
            return P.COMPACT
        return P.choose_route("learned" if learned else "learning_removed", feature, state, training)
    def path(route, outcome):
        return "wide_facts" if route==P.EXPANDED else ("compact_outcome" if outcome else "compact_facts")
    return {arm:path(view(arm in ("full", "no_outcome_review")),arm in ("full", "no_planner_learning")) for arm in ARMS}


class RichCase(R.E.ContextCase):
    def review(self, folder, packet, receipt):
        evidence=rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        if evidence["terminal"]:
            request={"messages":[{"role":"system","content":native.DIRECT_PROMPT},
                                 {"role":"user","content":json.dumps(packet,ensure_ascii=False)}]}
            native.reject_gold(packet)
            body,reserve=self.inner.provider.prepare(request)
            self.possible_direct=dict(request=request,body_sha256=native.digest(body),reserve=reserve,
                                      within_budget=self.inner.used+reserve<=200000,
                                      terminal=evidence["terminal"]["kind"])
        super().review(folder,packet,receipt)


def wide_path(scratch, row, public, seed, audit, archive, bank, out):
    assert not row["invalid_frozen_seed"]
    gate=R.Recorded(row["case"],P.EXPANDED,audit,archive.provider)
    bound,history,packet,cards=native.bootstrap(row["case"],public,seed)
    solver=RichCase(gate,bound,history,True)
    solver.possible_direct=None
    try:
        solver.solve(scratch,native.FixedTrial(),packet,cards)
        decision=solver.commit()
        status=solver.status
    except R.CompletedInvalid:
        decision,status=None,"completed_invalid"
    receipt=solver.group_checks.get("deployed",{}).get("receipt")
    value=dict(status=status,decision={"agent":decision["agent"],"step":decision["step"]} if decision else None,
               head="facts" if any(c["stage"]=="after" for c in gate.calls) else None,
               charges=gate.calls,relation=bool(receipt),handoff=bool(receipt and receipt.get("handoff")))
    possible=solver.possible_direct
    if possible:
        req=possible.pop("request")
        key=possible["body_sha256"]
        matches=bank.get(key,[])
        possible["exact_native_direct_reply_available"]=False
        for cid,arm in matches:
            stored=BASE.FACTS/"cases"/cid/arm/"after"
            if req==load(stored/"REQUEST.json"):
                rec=archive.slots[BASE.FACTS][cid,arm,"after"]
                origin=Path(rec["origin"])
                receipt,=load(origin/"api.json")["receipts"]
                assert origin.resolve().is_relative_to(BASE.ARCHIVE/"runs")
                assert receipt["request_hash"]==key and receipt["status"]=="COMPLETE"
                assert sha(origin/receipt["wire_response_file"])==receipt["response_sha256"]
                assert archive.provider.prepare(load(origin/"REQUEST.json"))[0]==archive.provider.prepare(req)[0]
                possible["exact_native_direct_reply_available"]=True
                break
        if not possible["exact_native_direct_reply_available"]:
            path=out/"missing_unrestricted_requests"/(key+".json")
            if path.exists():
                assert load(path)==req
            else:
                save(path,req)
        value["unrestricted_direct"]=possible
    return value


def compact_path(scratch,row,public,seed,archive,plan,choice):
    arm="terminal_routed" if choice=="compact_outcome" else "facts_only"
    value=BASE.solve(archive,scratch,row,public,seed,arm,plan)
    assert value.pop("plan")==plan
    receipt=None
    if value["head"]:
        folder=BASE.FACTS/"cases"/row["case"]/"route_parent"/"judge"
        request=load(folder/"REQUEST.json")
        assert native.digest(archive.provider.prepare(request)[0])==value["charges"][1]["request"]
        packet=json.loads(request["messages"][1]["content"])
        group,=packet["read_groups"]
        result=load(folder/"RESULT.json")
        receipt,_=native.flow.verify_receipt(result.get(group),packet["candidate_steps"],
                                              packet["common_sources"],packet["read_groups"][group])
    value.update(relation=bool(receipt),handoff=bool(receipt and receipt.get("handoff")))
    return value


def run(out):
    rows,audit=verify(out)
    archive=BASE.Archive()
    plans={r["case"]:r["plan"] for r in load(BASE.DEFAULT/"PLANS.json")}
    bank={}
    for (cid,arm,stage),record in archive.slots[BASE.FACTS].items():
        if arm in ("route_direct","coverage_direct") and stage=="after":
            bank.setdefault(record["request_hash"],[]).append((cid,arm))
    (out/"STARTED.json").open("x",encoding="utf-8").close()
    state=P.initial()
    frozen=None
    records=[]
    with tempfile.TemporaryDirectory(dir=out) as temp, ExitStack() as guard:
        for key in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("No network")))
        for row in rows:
            cid=row["case"]
            public,seed,seed_charge=archive.seed(row)
            training=row["phase"]=="calibration"
            if not training and frozen is None:
                assert len(records)==48
                frozen=deepcopy(state)
                save(out/"TRAINED_POLICY.json",dict(state=frozen,n=len(records),code=code_pins()))
            if frozen is not None:
                assert frozen==state
            feature=R.coverage_feature(cid,public,seed) if not row["invalid_frozen_seed"] else "invalid_seed"
            selected=alternatives(feature,state,training)
            pre=dict(case=cid,phase=row["phase"],feature=feature,choices=selected,before=native.digest(state))
            prefile=out/"choices"/cid/"BEFORE.json"
            save(prefile,pre)
            def execute(choice):
                target=Path(temp)/cid/choice
                if choice=="wide_facts":
                    return wide_path(target,row,public,seed,audit,archive,bank,out)
                return compact_path(target,row,public,seed,archive,plans[cid],choice)
            chosen=selected["full"]
            paths={chosen:execute(chosen)}
            first=paths[chosen]
            if training and feature!="invalid_seed":
                view=P.EXPANDED if chosen=="wide_facts" else P.COMPACT
                P.observe(state,feature,view,first["relation"],first["handoff"])
            after=native.digest(state)
            for choice in dict.fromkeys(selected.values()):
                if choice not in paths:
                    paths[choice]=execute(choice)
            assert after==native.digest(state)
            records.append(dict(**pre, pre_sha256=sha(prefile),after=after,paths=paths,seed=seed_charge))
            if len(records)%48==0:
                print(json.dumps(dict(processed=len(records))),flush=True)
    assert frozen is not None and state==frozen
    save(out/"PREDICTIONS.json",records)
    save(out/"PREDICTIONS_FROZEN.json",{name:sha(out/name) for name in
         ("PROTOCOL.json","PUBLIC_COHORT.json","TRAINED_POLICY.json","PREDICTIONS.json")})
    print(json.dumps(dict(sealed=True,n=len(records),new_calls=0)),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare","run"))
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    (prepare if args.phase=="prepare" else run)(args.out.resolve())
