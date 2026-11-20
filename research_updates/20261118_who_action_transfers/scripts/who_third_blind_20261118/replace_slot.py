"""Substitute a blinded diagnosis at a native dispatch point and debit it to that exact case."""
from contextlib import closing
from functools import partial
import json
from pathlib import Path

from grouped import trial

runner, a, policy, cohort = trial.runner, trial.a, trial.policy, trial.cohort
io = a.io
CONDITIONS = {
    "reference83": ("none", "indexed", "retain"),
    "paid_final": ("after", "indexed", "blind_alone"),
    "paid_final_third": ("after", "indexed", "anchored"),
    "paid_final_keep": ("after", "indexed", "retain"),
    "paid_final_original": ("after", "original", "blind_alone"),
    "paid_reader": ("judge", "indexed", "blind_alone"),
    "paid_reader_keep": ("judge", "indexed", "retain"),
    "closed_final": ("closed", "indexed", "blind_alone"),
    "closed_final_keep": ("closed", "indexed", "retain"),
    "seed_only_proposal": ("before", "indexed", "blind_alone"),
}


class Replaced(Exception):
    """The alternate request has completed and its own source-based verdict is ready."""


def native_request(stage, prompt, packet):
    return io.Request.build(stage, {"messages":[{"role":"system","content":prompt},
               {"role":"user","content":json.dumps(packet,ensure_ascii=False)}]})


class ReplaceableCase(a.EfficientCase):
    def __init__(self, reviews, *args, context, settings, observations, **kwargs):
        super().__init__(reviews,*args,**kwargs)
        self.session=reviews.session
        self.case_row,self.public=context[self.session.case]
        self.stage,self.view,self.rule=settings
        self.observations=observations
        self.proposal=None
        self.switched=None

    def consider(self, stage, original, *, previously_pruned=False):
        seed=a.e.executable_seed(self.session.accepted[0],self.public)
        base={key:seed[key] for key in ("agent","step")}
        trace=runner.roles.text.Trace(self.public,a.b.registry(self.public))
        items=runner.roles.build(trace,seed,self.proposal,base)
        if not any(item["cite"] for item in items):
            return
        case=self.case_row["case"]
        event=dict(stage=stage,view=self.view,rule=self.rule,original=original.key if original else None,
                   third=items,previously_pruned=previously_pruned,entered_at=len(self.session.accepted))
        self.observations[case]=event
        def inspect(req):
            return self.session.ledger.inspect(case,len(self.session.accepted),req)
        if original is not None:
            native_state=inspect(original)
            if native_state not in ("new","cached"):
                event.update(status="unaffordable_original",cap=native_state)
                return
        req=io.Request.build(self.view,io.public_messages(self.public,self.case_row["group"],self.view))
        if any(reply.charge["stage"]==self.view for reply in self.session.accepted):
            raise ValueError("The substitute slot was already used on this case")
        state=inspect(req)
        if state not in ("new","cached"):
            event.update(status="unaffordable_blind",cap=state)
            return
        reply=self.session.ask(req)
        assessment=policy.inspect_view(trace,self.public,items,io.parse_plain(reply.content,self.case_row["filename"]),
                                       policy.independent.rationale(reply.content))
        cell=runner.commit(case,self.public,seed,base,assessment,[self.rule])[self.rule]
        event.update(status="replaced",request=req.key,response=reply.raw_sha256,assessment=assessment,
                     registered=cell,displaced_reserve=original.reserve if original else 0)
        self.switched=cell["decision"]
        self.status="independent_"+cell["status"]
        raise Replaced

    def ask(self,folder,prompt,payload):
        stage=folder.name
        if self.stage==stage:
            # A Reader already ruled out by the native feasibility test never occupied a paid slot.
            if stage!="judge" or not (self.prune and a.policy.reader_exclusion(payload)):
                original=(io.Request.build("before",self.plan.expanded) if stage=="before" and self.route=="expanded"
                          else native_request(stage,prompt,payload))
                self.consider(stage,original)
        value=super().ask(folder,prompt,payload)
        if stage=="before":
            self.proposal=value
        return value

    def review(self,folder,packet,receipt):
        if self.stage=="closed":
            ev=a.e.compact.B.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
            head=a.e.compact.B.rule.review_head("terminal_routed",ev) if self.head=="routed" else "facts"
            veto=a.policy.final_exclusion(head,packet,receipt)
            if self.prune and veto:
                self.reader_receipt=receipt
                self.edge,self.terminal_edge=bool(ev["edge"]),bool(ev["terminal"])
                self.selected,self.pruned=head,veto
                self.consider("closed",None,previously_pruned=True)
        return super().review(folder,packet,receipt)

    def solve(self,*args):
        try:
            return super().solve(*args)
        except Replaced:
            return {}

    def commit(self):
        return self.switched if self.switched is not None else super().commit()


def execute(name,rows,publics,exchanges,folder,caps,binding):
    settings=CONDITIONS[name]
    folder.mkdir(parents=True,exist_ok=True)
    schedule=cohort.scheduler()
    schedule.ExcludedReader=a.ExcludedReader
    model=a.policy.Experience()
    results, phases={},{}
    for phase in runner.PHASES:
        order=[r for r in rows if r["phase"]==phase]
        observations={}
        ctx={r["case"]:(r,publics[r["case"]]) for r in order}
        order_hash=a.e.core.digest([(r["case"],r["group"],r["filename"],a.e.core.digest(publics[r["case"]])) for r in order])
        key=dict(binding=binding,phase=phase,condition=name,order=order_hash,code=trial.sha(Path(__file__)),
                 runner=trial.sha(Path(runner.__file__)),proof=trial.sha(Path(policy.__file__)))
        schedule.EfficientCase=partial(ReplaceableCase,context=ctx,settings=settings,observations=observations)
        with closing(a.budget.CohortLedger(folder/(phase+".sqlite"),caps[phase]["calls"],caps[phase]["tokens"],key)) as physical:
            clock=a.budget.Timeline(physical)
            values,report=schedule.execute_phase("online",order,publics,exchanges,folder/phase,clock,model)
            assert physical.totals()==clock.totals()==report["final"]
            for row in order:
                case=row["case"]
                value=values[case]
                decision=cohort.grouped_trial.terminal(row,publics[case],value,physical.db)
                results[case]=dict(decision=decision,charges=value["charges"],event=observations.get(case))
        phases[phase]={k:report[k] for k in ("caps","seeds","base","final","unstarted","opening_order","start_state","end_state")}
    return results,phases
