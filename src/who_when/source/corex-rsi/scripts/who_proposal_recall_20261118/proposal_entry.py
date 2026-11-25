"""Run a source-triggered alternative proposal under the original Who&When case budget."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_dynamic_wire_20261118"))
import wire_study as previous
from selective_worktree_rules import who_omitted_evidence as evidence
from original_windows import augment

e,io,b=previous.e,previous.io,previous.b
ARMS=("source_guided","learned","without_extra_windows","without_reopening","without_source_admission",
      "unconditional_windows","retained80")


@dataclass
class Plan:
    ordinary: dict
    expanded: dict
    marks: tuple
    changed: bool
    group: str


def literal(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))


@lru_cache(maxsize=2)
def prepare(case,public_json,seed_json):
    public,seed=json.loads(public_json),json.loads(seed_json)
    _,history,packet,_=e.native.bootstrap(case,public,seed)
    ordinary={k:packet[k] for k in ("task","reference_task_answer","incumbent")}
    ordinary.update(original_events=packet["original_events"],step_catalog=packet["step_catalog"],
                    terminal_observations=e.native.flow.terminal_events(history))
    req={"messages":[dict(role="system",content=e.native.flow.PROPOSE),
                     dict(role="user",content=json.dumps(ordinary,ensure_ascii=False))]}
    extra,stats=augment(req,history,lambda value:io.Request.build("before",value).reserve)
    expanded=json.loads(extra["messages"][1]["content"])
    marks=tuple(evidence.locate(history,seed,ordinary,expanded))
    return Plan(req,extra,marks,stats["changed"],evidence.group(marks))


def plan_for(case,public,seed):
    return prepare(case,literal(public),literal(seed))


def select(plan,arm,repeated,state):
    if arm not in ARMS:
        raise ValueError("Unknown proposal ablation")
    if arm=="retained80" or not plan.changed or (repeated and arm=="without_reopening"):
        return "default"
    if not plan.marks and arm!="unconditional_windows":
        return "default"
    if arm=="without_extra_windows" or (arm=="learned" and state and not state[plan.group]["use_expansion"]):
        return "compact"
    return "expanded"


class RecordingReviews(e.Reviews):
    def __init__(self,session):
        super().__init__(session)
        self.proposal=None

    def generate(self,folder,request,output=2048):
        value=super().generate(folder,request,output)
        if Path(folder).name=="before":
            self.proposal=value.get("alternative_step")
        return value


class ProposalCase(e.native.flow.StateFlowCase):
    def __init__(self,reviews,bound,history,plan,route):
        super().__init__(reviews,bound,history,True)
        self.plan=plan
        self.route=route
        self.reader_receipt=None

    def ask(self,folder,prompt,payload):
        if folder.name=="before":
            if prompt!=e.native.flow.PROPOSE or json.dumps(payload,ensure_ascii=False)!=self.plan.ordinary["messages"][1]["content"]:
                raise ValueError("Native proposer changed before the source-window intervention")
            if self.route=="expanded":
                payload=json.loads(self.plan.expanded["messages"][1]["content"])
        return super().ask(folder,prompt,payload)

    def review(self,folder,packet,receipt):
        self.reader_receipt=receipt
        return super().review(folder,packet,receipt)


def solve(case,public,seed,folder,reviews,plan,route,arm):
    bound,history,packet,cards=e.native.bootstrap(case,public,seed)
    solver=ProposalCase(reviews,bound,history,plan,route)
    incumbent={k:seed[k] for k in ("agent","step")}
    try:
        solver.solve(Path(folder),e.native.FixedTrial(),packet,cards)
        accepted=solver.commit()
    except b.B.InvalidWire:
        return None,"completed_invalid",None,None
    except io.BudgetStop:
        return incumbent,"budget_retained_seed",None,None
    current={k:accepted[k] for k in ("agent","step")} if accepted else None
    receipt=solver.reader_receipt
    info=dict(reader=receipt is not None,native=current,status=solver.status,
              direction=(receipt or {}).get("direction"),relation=(receipt or {}).get("relation"))
    if (current!=incumbent or arm=="without_source_admission" or not receipt
            or type(reviews.proposal) is not int or reviews.proposal not in cards):
        return current,solver.status,info,None
    i=reviews.proposal
    mark=evidence.registerable(plan.marks,i,receipt,solver.sources,history)
    if not mark:
        return current,solver.status,info,None
    target=dict(step=i,agent=cards[i]["recorded_speaker"])
    action=dict(start=mark.start,end=mark.end,kind="reader_and_later_correction")
    reason=receipt["finding"]
    registered,status,citation=b.nom.commit(bound,history,target,action,reason)
    if not registered:
        return current,solver.status,info,None
    assert citation["sha256"]==mark.sha256 and registered==target
    return registered,status,info,citation


def run_case(case,group,filename,public,folder,exchange,arm="source_guided",state=None):
    e.native.reject_gold(public)
    if arm not in ARMS:
        raise ValueError("Unknown proposal condition")
    if hasattr(exchange,"bind"):
        exchange.bind(dict(case=case,group=group,filename=filename,public_hash=e.core.digest(public),arm=arm,
                           learning=e.core.digest(state),entry=b.sha(Path(__file__)),evidence=b.sha(Path(evidence.__file__)),
                           windows=b.sha(HERE/"original_windows.py"),retained=b.sha(Path(e.__file__)),
                           provider=e.HTTP_SHA,template=b.sha(io.TEMPLATE)))
    session=io.Session(exchange)
    initial=session.ask(io.Request.build("seed",io.public_messages(public,group,"seed")))
    fee={k:initial.charge[k] for k in ("request","response","tokens")}
    seed=e.executable_seed(initial,public)
    reviews=RecordingReviews(session)
    plan=None
    route="default"
    repeated=False
    if seed:
        repeated=e.compact.context(public["history"],seed)=="repeated_state"
        if arm!="retained80":
            plan=plan_for(case,public,seed)
            route=select(plan,arm,repeated,state)
    if route=="default":
        decision,status,info=e.native_choice(case,public,seed,folder,reviews,True,e.native.FixedTrial(),None,True,True,None)
        evidence_citation=None
    else:
        decision,status,info,evidence_citation=solve(case,public,seed,folder,reviews,plan,route,arm)
    owned=e.owned_choice(case,public,seed,decision)
    observed=b.entry.decide(case,public,seed,{"decision":owned},b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=b.parent.decide(case,public,seed,observed,["phase_aware"])["phase_aware"]["decision"]
    native_charges=session.post
    row=dict(case=case,group=group,filename=filename)
    answer,extra,final_route=e.retained.decide(row,public,seed,base,native_charges,fee,reviews,"early_repair")
    assert session.post==native_charges+extra
    i=reviews.proposal
    cards=b.registry(public)
    contender=dict(step=i,agent=cards[i]["recorded_speaker"]) if type(i) is int and i in cards and seed and i!=seed["step"] else None
    return dict(**answer,seed_charge=fee,charges=session.post,native_charges=native_charges,additional=extra,
        route=final_route,proposal_route=route,reopened=repeated and route!="default",proposal=contender,
        source_citation=evidence_citation,native_status=status,review=info,context=plan.group if plan else "unexamined",
        marks=[asdict(m) for m in plan.marks] if plan else [],incumbent={k:seed[k] for k in ("agent","step")} if seed else None)
