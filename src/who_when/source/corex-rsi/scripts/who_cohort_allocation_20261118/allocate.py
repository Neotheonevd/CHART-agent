"""Execute a complete two-phase Who&When cohort with dispatch-time accounting."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_reopened_review_20261118"))
import followup as parent
from selective_worktree_rules import who_cohort_budget as budget, who_review_allocation as policy

u,p,s,e,io,b=parent.u,parent.p,parent.s,parent.e,parent.u.io,parent.p.b
ARMS=("online","frozen48","without_value_memory","without_price_memory","fixed_priority","in_order","without_proof_pruning",
      "pooled_online","pooled_fixed","efficient80","pruned_all","original81","original80")
LIMITED=set(ARMS)-{"pruned_all","original81","original80"}
STOPS=("call_cap","token_cap","case_cap")


@lru_cache(maxsize=256)
def cached_plan(case,public_json,seed_json):
    return p.prepare(case,public_json,seed_json)


@lru_cache(maxsize=256)
def cached_features(public_json,seed_json,speaker):
    return policy.descriptors(json.loads(public_json),json.loads(seed_json),speaker)


class ExcludedReader(Exception):
    pass


class EfficientCase(u.Review):
    def __init__(self,reviews,bound,history,plan,route,head,prune):
        super().__init__(reviews,bound,history,plan,route,head)
        self.prune=prune
        self.pruned=None

    def ask(self,folder,prompt,payload):
        if self.prune and folder.name=="judge":
            self.pruned=policy.reader_exclusion(payload)
            if self.pruned:
                raise ExcludedReader()
        if folder.name=="before" and self.route=="compact":
            return e.native.flow.StateFlowCase.ask(self,folder,prompt,payload)
        return super().ask(folder,prompt,payload)

    def review(self,folder,packet,receipt):
        ev=e.compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.selected=e.compact.B.rule.review_head("terminal_routed",ev) if self.head=="routed" else "facts"
        if self.prune:
            self.pruned=policy.final_exclusion(self.selected,packet,receipt)
            if self.pruned:
                self.reader_receipt=receipt
                self.edge,self.terminal_edge=bool(ev["edge"]),bool(ev["terminal"])
                self.paths,self.status={},self.pruned
                return
        return super().review(folder,packet,receipt)


def initial(row,public,book,exchange):
    case=row["case"]
    session=budget.FundedSession(book,case,exchange)
    req=io.Request.build("seed",io.public_messages(public,row["group"],"seed"))
    reply=session.ask(req)
    seed=e.executable_seed(reply,public)
    return session,reply,seed


def run_case(row,public,folder,book,exchange,*,reopen=False,prune=True,initial_only=False):
    row={k:row[k] for k in ("case","group","filename")}
    c=row["case"]
    e.native.reject_gold(public)
    session,first,seed=initial(row,public,book,exchange)
    fee={k:first.charge[k] for k in ("request","response","tokens")}
    closed=bool(seed and e.compact.context(public["history"],seed)=="repeated_state")
    reviews=p.RecordingReviews(session)
    incumbent={k:seed[k] for k in ("agent","step")} if seed else None
    model_decision=incumbent
    observed=None
    if seed and not initial_only and (not closed or reopen):
        route="expanded" if closed else "compact"
        plan=cached_plan(c,p.literal(public),p.literal(seed)) if closed else None
        bound,history,packet,cards=e.native.bootstrap(c,public,seed)
        solver=EfficientCase(reviews,bound,history,plan,route,"facts" if closed else "routed",prune)
        try:
            solver.solve(Path(folder),e.native.FixedTrial(),packet,cards)
            winner=solver.commit()
            model_decision={k:winner[k] for k in ("agent","step")} if winner else None
        except b.B.InvalidWire:
            model_decision=None
        except (io.BudgetStop,ExcludedReader):
            model_decision=incumbent
        before=next((x for x in session.post if x["stage"]=="before"),{})
        receipt=solver.reader_receipt or {}
        evidence=(solver.edge and receipt.get("handoff",{}).get("status")!="preserved")
        observed=dict(route=route,before_reserve=before.get("reserve",0),alternative_evidence=bool(evidence),
            selected_head=solver.selected,pruned=solver.pruned,native_changed=model_decision!=incumbent)
    owned=e.owned_choice(c,public,seed,model_decision)
    checked=b.entry.decide(c,public,seed,{"decision":owned},b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=b.parent.decide(c,public,seed,checked,["phase_aware"])["phase_aware"]["decision"]
    native_cost=session.post
    result,extras,_=e.retained.decide(row,public,seed,base,native_cost,fee,reviews,"early_repair")
    assert session.post==native_cost+extras
    if observed is not None:
        observed.update(post_tokens=sum(v["tokens"] for v in session.post),denied=bool(session.denied))
    return dict(**result,closed=closed,charges=[first.charge,*session.post],observed=observed,denied=session.denied)


def record_ledger(records,original):
    charges=[x for r in records.values() for x in r["charges"]]
    assert len(charges)==original["calls"] and sum(x["tokens"] for x in charges)==original["tokens"]


def execute(arm,cohort,publics,exchange_by_case,folder,phase_caps,*,work_identity):
    """Bind each seed first; schedule the new native review only on a case with no post-seed charges."""
    if arm not in ARMS:
        raise ValueError("Unknown allocation condition")
    model=policy.Experience()
    outputs,phases={},{}
    for phase in ("calibration","evaluation"):
        rows=[r for r in cohort if r["phase"]==phase]
        cap=phase_caps[phase] if arm in LIMITED else dict(calls=4*len(rows),tokens=1000000*len(rows))
        folder.mkdir(parents=True,exist_ok=True)
        ledger=budget.CohortLedger(folder/(phase+".sqlite"),cap["calls"],cap["tokens"],
            dict(identity=work_identity,arm=arm,phase=phase,order=e.core.digest([r["case"] for r in rows])))
        try:
            timeline=budget.Timeline(ledger)
            result,report=execute_phase(arm,rows,publics,exchange_by_case,folder/phase,timeline,model)
            assert timeline.totals()==ledger.totals()
        finally:
            ledger.close()
        outputs.update(result)
        phases[phase]=report
    return outputs,phases


def execute_phase(arm,rows,publics,exchanges,folder,ledger,model):
    priors,features,results,candidates={}, {}, {}, {}
    pruning=arm not in ("original80","original81","without_proof_pruning")
    pooled=arm in ("pooled_online","pooled_fixed")
    learning=arm in ("online","frozen48","without_price_memory","without_value_memory","without_proof_pruning","pooled_online")
    update=learning and (arm!="frozen48" or (rows and rows[0]["phase"]=="calibration"))
    start=model.export()
    for row in rows:
        c=row["case"]
        _,_,seed=initial(row,publics[c],ledger,exchanges(c))
        priors[c]=seed
        if seed:
            speaker=b.registry(publics[c])[seed["step"]]["recorded_speaker"]
            features[c]=cached_features(p.literal(publics[c]),p.literal(seed),speaker)
    seeds_total=ledger.totals().copy()
    for i,row in enumerate(rows):
        c=row["case"]
        result=run_case(row,publics[c],folder/c/"base",ledger,exchanges(c),prune=pruning,initial_only=pooled)
        results[c]=result
        if update and result["observed"]:
            model.observe(features[c],result["observed"])
        if (priors[c] and (result["closed"] or pooled) and len(result["charges"])==1 and arm not in ("original80","efficient80")):
            plan=cached_plan(c,p.literal(publics[c]),p.literal(priors[c]))
            first=io.Request.build("before",plan.expanded if result["closed"] else plan.ordinary)
            candidates[c]=(i,row,first)
    base_total=ledger.totals().copy()
    order=[]
    unstarted=Counter()
    while candidates:
        def rank(c):
            i,_,req=candidates[c]
            if arm in ("in_order","original81","pruned_all"):
                return (0,i)
            contract="expanded" if results[c]["closed"] else "compact"
            priority=model.priority(features[c],req.reserve,
                value_memory=learning and arm!="without_value_memory",price_memory=learning and arm!="without_price_memory",contract=contract)
            return (-priority,i)
        case=min(candidates,key=rank)
        _,row,req=candidates.pop(case)
        if ledger.calls-ledger.totals()["calls"]<3:
            unstarted["fewer_than_three_calls"]=len(candidates)+1
            break
        admission=ledger.inspect(case,1,req)
        if admission not in ("new","cached"):
            unstarted[admission]+=1
            continue
        before=ledger.totals()
        value=run_case(row,publics[case],folder/case/"reopened",ledger,exchanges(case),reopen=True,prune=pruning)
        first_sent=next((v for v in value["charges"] if v["stage"]=="before"),None)
        if first_sent:
            assert first_sent["request"]==req.key and first_sent["reserve"]==req.reserve
        if update:
            model.observe(features[case],value["observed"])
        results[case]=value
        after=ledger.totals()
        order.append(dict(case=case,route="expanded" if value["closed"] else "compact",
            stage_calls=after["calls"]-before["calls"],tokens=after["tokens"]-before["tokens"],
            stratum=model.key(features[case]),before_reserve=req.reserve))
    final=ledger.totals()
    assert not final["reserved"] and not final["blocked"] and final["calls"]<=ledger.calls and final["tokens"]<=ledger.tokens
    record_ledger(results,final)
    return results,dict(caps=dict(calls=ledger.calls,tokens=ledger.tokens),seeds=seeds_total,base=base_total,final=final,
        unstarted=dict(unstarted),opening_order=order,start_state=start,end_state=model.export(),
        source_features=features)
