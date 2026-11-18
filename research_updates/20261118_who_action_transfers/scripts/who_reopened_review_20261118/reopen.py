"""Reopen skipped Who&When cases without replacing any originally active reviewer."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_proposal_recall_20261118"))
import proposal_entry as p
from archive_exchange import MissingRequest

e,io,b,s=p.e,p.io,p.b,p.previous
ARMS=("reopen_expanded","reopen_compact","reopen_compact_routed","reopen_linked","learned","retained80")
PARTIAL="reopen_expanded_routed"


class Prefix:
    def __init__(self,exchange):
        self.exchange=exchange
        self.first=None
        self.key=None
        self.order=[]

    def __call__(self,ordinal,request):
        if ordinal==0 and self.first is not None:
            if self.key!=request.key or request.stage!="seed":
                raise ValueError("Changed seed cannot reuse an initial response")
            return self.first
        if ordinal!=len(self.order):
            raise ValueError("The reopened path lost an earlier exchange")
        raw=self.exchange(ordinal,request)
        if ordinal==0:
            self.key=request.key
            self.first=raw
        self.order.append(request.key)
        return raw


class Review(p.ProposalCase):
    def __init__(self,reviews,bound,history,plan,route,head):
        super().__init__(reviews,bound,history,plan,route)
        self.head=head
        self.selected=None
        self.edge=False
        self.terminal_edge=False

    def review(self,folder,packet,receipt):
        self.reader_receipt=receipt
        ev=e.compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.edge=bool(ev["edge"])
        self.terminal_edge=bool(ev["terminal"])
        self.selected=e.compact.B.rule.review_head("terminal_routed",ev) if self.head=="routed" else "facts"
        if self.selected=="direct":
            raw=self.ask(folder/"after",e.native.DIRECT_PROMPT,packet)
            self.paths,self.status=e.native.decide_direct(raw,packet,receipt,self.sources,self.incumbent)
            return
        return e.native.flow.StateFlowCase.review(self,folder,packet,receipt)


def learn(examples):
    votes={g:dict(compact=0,expanded=0,usable=0,cases=0) for g in ("linked","unlinked")}
    for q in examples:
        v=votes[q["stratum"]]
        v["cases"]+=1
        compact,expanded=q["compact"],q["expanded"]
        v["usable"]+=int(max(compact,expanded)>0)
        if compact!=expanded:
            v["compact" if compact>expanded else "expanded"]+=1
    return {k:{**v,"route":("default" if v["usable"]<2 else
                            "expanded" if v["expanded"]-v["compact"]>=2 else "compact")} for k,v in votes.items()}


def run(row,public,folder,exchange,arm,state=None):
    if arm not in (*ARMS,PARTIAL):
        raise ValueError("Unknown reopening condition")
    row={k:row[k] for k in ("case","group","filename")}
    case=row["case"]
    e.native.reject_gold(public)
    if hasattr(exchange,"bind"):
        exchange.bind(dict(case=case,group=row["group"],filename=row["filename"],public_hash=e.core.digest(public),
            arm=arm,state=e.core.digest(state),entry=b.sha(Path(__file__)),proposal=b.sha(Path(p.__file__)),
            rule=b.sha(Path(p.evidence.__file__)),windows=b.sha(p.HERE/"original_windows.py"),parent=b.sha(Path(e.__file__)),
            provider=e.HTTP_SHA,template=b.sha(io.TEMPLATE)))
    prefix=Prefix(exchange)
    session=io.Session(prefix)
    first=session.ask(io.Request.build("seed",io.public_messages(public,row["group"],"seed")))
    seed=e.executable_seed(first,public)
    closed=bool(seed and e.compact.context(public["history"],seed)=="repeated_state")
    route="default"
    head="facts"
    stratum=None
    if closed and arm!="retained80":
        plan=p.plan_for(case,public,seed)
        stratum="linked" if plan.marks else "unlinked"
        if arm=="reopen_linked":
            route="expanded" if plan.marks else "default"
        elif arm=="learned" and state is not None:
            route=state[stratum]["route"]
        else:
            route="compact" if arm in ("reopen_compact","reopen_compact_routed") else "expanded"
        head="routed" if arm in ("reopen_compact_routed",PARTIAL) else "facts"
    if route=="default":
        retained=e.run_case(case,row["group"],row["filename"],public,folder,prefix)
        assert len(prefix.order)==1+len(retained["charges"])
        return dict(decision=retained["decision"],citation=retained["citation"],status=retained["status"],seed_charge=retained["seed_charge"],
            charges=retained["charges"],closed=closed,route=route,head=None,stratum=stratum,quality=0,proposal=None,incumbent=None)
    fee={k:first.charge[k] for k in ("request","response","tokens")}
    reviews=p.RecordingReviews(session)
    bound,history,packet,cards=e.native.bootstrap(case,public,seed)
    solver=Review(reviews,bound,history,plan,route,head)
    incumbent={k:seed[k] for k in ("agent","step")}
    try:
        solver.solve(Path(folder),e.native.FixedTrial(),packet,cards)
        value=solver.commit()
        native={k:value[k] for k in ("agent","step")} if value else None
    except b.B.InvalidWire:
        native=None
    except io.BudgetStop:
        native=incumbent
    except MissingRequest as missing:
        if arm!=PARTIAL or missing.stage!="after":
            raise
        return dict(pending=dict(stage=missing.stage,request=missing.key,reserve=session.failed["reserve"]),
                    seed_charge=fee,charges=session.post,closed=closed,route=route,head=solver.selected,
                    stratum=stratum,incumbent=incumbent,proposal=reviews.proposal)
    owned=e.owned_choice(case,public,seed,native)
    observed=b.entry.decide(case,public,seed,{"decision":owned},b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=b.parent.decide(case,public,seed,observed,["phase_aware"])["phase_aware"]["decision"]
    path=session.post
    result,extra,_=e.retained.decide(row,public,seed,base,path,fee,reviews,"early_repair")
    assert session.post==path+extra and len(prefix.order)==1+len(session.post)
    usable=solver.edge and (solver.reader_receipt or {}).get("handoff",{}).get("status")!="preserved"
    quality=(2 if solver.terminal_edge else 1) if usable else 0
    return dict(**result,seed_charge=fee,charges=session.post,closed=closed,route=route,head=solver.selected,stratum=stratum,
        quality=quality,proposal=reviews.proposal,incumbent=incumbent)
