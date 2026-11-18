"""Run a Who&When policy from a public case and actual wire replies, without a stored seed or plan."""
from collections import Counter
import importlib.util
from pathlib import Path
import sys
import types

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_binding_fallback_20261118"))
import fallback as retained
from selective_worktree_rules import who_model_io as io, who_audited_exchange as durable, who_review_experience as experience
from v28_rsi import core

b=retained.b
compact=b.entry.x.p.entry.parent
native=compact.native
HTTP_SHA="90654baaa2d3debf46a1c4211fdf3dc04f9399fe4eedae6d419a6fb296c14168"


def http_library():
    """Load the historical provider's code, with its canonical serializer, in an isolated package."""
    pkg="who_retained_http_library"
    name=pkg+".structured_transport"
    if name in sys.modules:
        return sys.modules[name]
    source=HERE/"structured_transport.py"
    if b.sha(source)!=HTTP_SHA:
        raise ValueError("The audited provider source changed")
    package=types.ModuleType(pkg);package.__path__=[str(HERE)]
    sys.modules[pkg]=package
    sys.modules[pkg+".corex_runtime"]=core
    spec=importlib.util.spec_from_file_location(name,source)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


class Reviews:
    def __init__(self,session):
        self.session=session

    def generate(self,folder,request,output=2048):
        stage=Path(folder).name
        if stage not in io.NATIVE or output!=2048:
            raise ValueError("Unexpected native review slot")
        reply=self.session.ask(io.Request.build(stage,request))
        if reply.parsed is None:
            raise b.B.InvalidWire()
        return reply.parsed

    def wire(self,row,seed,cost):
        initial=self.session.accepted[0]
        if initial.raw_sha256!=cost["response"]:
            raise ValueError("Initial diagnosis is not bound to this case")
        return None if seed else b.policy.prefix(initial.wire)

    def read(self,row,public,cards,prior):
        if self.session.post!=prior:
            raise ValueError("Review budget differs from the current path")
        options,added,seen=[],[],[]
        for stage in io.PLAIN:
            req=io.Request.build(stage,io.public_messages(public,row["group"],stage))
            if not self.session.admits(req):
                seen.append(dict(view=stage,status="call_or_token_limit"))
                continue
            reply=self.session.ask(req)
            parsed=io.parse_plain(reply.content.strip(),row["filename"])
            candidate=b.policy.independent_nomination.register(parsed,cards)
            why=b.policy.independent_nomination.rationale(reply.content.strip())
            offer=(b.policy.offer(public["history"],cards,candidate["step"],b.policy.transfers.diagnostic(why)[0],stage,
                                  require_witness=False) if candidate else None)
            options.append(offer);added.append(reply.charge)
            status="registered" if candidate else ("unregistered" if parsed else "unparsed")
            seen.append(dict(view=stage,status=status,proposal=b.clean(offer),request=req.key))
        return options,added,seen


def executable_seed(reply,public):
    seed=reply.parsed
    if not (isinstance(seed,dict) and type(seed.get("step")) is int and 0<=seed["step"]<len(public["history"])
            and isinstance(seed.get("agent"),str) and seed["agent"].strip() and isinstance(seed.get("reason"),str)):
        return {}
    native.reject_gold(seed)
    return seed


class FinalReview(native.DirectCase):
    def __init__(self, reviews, bound, history, competition, state, routing, forced):
        super().__init__(reviews,bound,history,competition)
        self.state=state
        self.routing=routing
        self.forced=forced
        self.diagnostic=None

    def review(self,folder,packet,receipt):
        evidence=compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        group=experience.context(evidence)
        fixed=compact.B.rule.review_head("terminal_routed",evidence)
        if fixed!=experience.default_head(group):
            raise ValueError("Inconsistent fixed reviewer")
        head=self.forced or (self.state[group]["head"] if self.routing and self.state else fixed)
        if not self.contrast:
            head="separate"
        self.diagnostic=dict(context=group,head=head,fixed_head=fixed,reader_registered=receipt is not None,
                             candidate_step=self.comparison["alternative"])
        reviewer=native.DirectCase if head=="direct" else native.flow.StateFlowCase
        return reviewer.review(self,folder,packet,receipt)


def native_choice(case,public,seed,folder,reviews,competition,trial,state,routing,admission,forced):
    if not seed:
        return None,"invalid_seed",None
    incumbent={k:seed[k] for k in ("agent","step")}
    if compact.context(public["history"],seed)=="repeated_state":
        return incumbent,"retain_seed",None
    bound,history,packet,cards=native.bootstrap(case,public,seed)
    solver=FinalReview(reviews,bound,history,competition,state,routing,forced)
    try:
        solver.solve(Path(folder),trial,packet,cards)
        result=solver.commit()
    except b.B.InvalidWire:
        return None,"completed_invalid",solver.diagnostic
    except io.BudgetStop:
        # An unaffordable request was never sent. The previously observed seed remains available.
        return incumbent,"budget_retained_seed",solver.diagnostic
    chosen={k:result[k] for k in ("agent","step")} if result else None
    meta=solver.diagnostic
    if meta:
        i=meta.pop("candidate_step")
        meta.update(incumbent=incumbent,candidate=dict(step=i,agent=cards[i]["recorded_speaker"]),
                    registered=chosen,held=False)
        if admission and state and state[meta["context"]]["hold_switch"] and chosen==meta["candidate"]:
            chosen=incumbent
            meta["held"]=True
    return chosen,solver.status,meta


def owned_choice(case,public,seed,decision):
    """Original owned-action registration, factored to accept either native adjudicator's decision."""
    owner=b.entry.parent
    if not seed or not decision or decision!={k:seed[k] for k in ("agent","step")}:
        return decision
    history=public["history"]
    groups=owner.x.observed(public)
    family,offers,certificates=owner.cert.inspect(history,seed,groups)
    selected=owner.cert.choose("owned_certificate",offers,certificates)
    if not selected:
        return decision
    episode,=(e for e in groups[seed["agent"],family] if e.chain.shape()==selected["chain"])
    witnesses=[r["distinguishing"] for r in certificates["own"]["rivals"]]
    support=Counter(w["term"] for w in witnesses)
    best=min(witnesses,key=lambda w:(-support[w["term"]],w["query_span"][0],w["field_span"][0]))
    step=selected["step"]
    left,right=owner.original_span(history,episode,step,best["field_span"])
    if right-left>220:
        return decision
    start=max(0,left-min(50,220-(right-left)))
    end=min(len(history[step]["content"]),start+220)
    offer={**selected,"action":dict(start=start,end=end,kind="distinguishing_owned_action")}
    target,_,_=owner.x.p.entry.commit(case,public,seed,offer)
    return target or decision


def run_case(case,group,filename,public,folder,exchange,*,competition=True,trial=None,state=None,
             routing=True,admission=True,forced=None):
    native.reject_gold(public)
    if forced not in (None,"direct","facts"):
        raise ValueError("Unknown forced review contract")
    controller=trial if trial is not None else native.FixedTrial()
    if hasattr(exchange,"bind"):
        exchange.bind(dict(case=case,group=group,filename=filename,public_sha256=core.digest(public),
                           competition=competition,controller=controller.active_hash,state=core.digest(state),
                           routing=routing,admission=admission,forced=forced,entry=b.sha(Path(__file__)),
                           experience=b.sha(Path(experience.__file__)),transport=b.sha(Path(io.__file__)),
                           provider=HTTP_SHA,adapter=b.sha(Path(durable.__file__)),template=b.sha(io.TEMPLATE)))
    session=io.Session(exchange)
    first=session.ask(io.Request.build("seed",io.public_messages(public,group,"seed")))
    seed=executable_seed(first,public)
    fee={k:first.charge[k] for k in ("request","response","tokens")}
    row=dict(case=case,group=group,filename=filename)
    reviews=Reviews(session)
    decision,status,meta=native_choice(case,public,seed,folder,reviews,competition,controller,state,routing,admission,forced)
    owned=owned_choice(case,public,seed,decision)
    observed=b.entry.decide(case,public,seed,{"decision":owned},b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=b.parent.decide(case,public,seed,observed,["phase_aware"])["phase_aware"]["decision"]
    native_charges=session.post
    answer,extra,route=retained.decide(row,public,seed,base,native_charges,fee,reviews,"early_repair")
    if session.post!=native_charges+extra:
        raise ValueError("Final registration lost a review charge")
    return dict(**answer,route=route,native_status=status,review=meta,seed_charge=fee,charges=session.post,
                native_charges=native_charges,additional=extra)
