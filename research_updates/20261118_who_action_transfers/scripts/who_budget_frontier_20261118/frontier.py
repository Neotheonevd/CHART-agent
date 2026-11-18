"""Schedule the next unsent query of each case and continue from its exact paid prefix."""
from collections import Counter
from dataclasses import dataclass,field
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"who_cohort_allocation_20261118"))
import cohort_trial as previous
from selective_worktree_rules import who_frontier_experience as experience

a,s,io=previous.a,previous.s,previous.io
ARMS=("frontier","frozen48","no_learning","without_grounding","finish_started","cost_only","frontier90","frontier110")


class NextRequest(Exception):
    def __init__(self,ordinal,request):
        self.ordinal=ordinal
        self.request=request


class PaidPrefix:
    def __init__(self,timeline):
        self.timeline=timeline

    def inspect(self,case,n,req):
        prefix=self.timeline.by_case.get(case,[])
        if n<len(prefix):
            return self.timeline.inspect(case,n,req)
        if n!=len(prefix):
            raise ValueError("Cannot quote a request beyond an unpaid predecessor")
        return "new"

    def request(self,case,n,req,exchange):
        if self.inspect(case,n,req)=="cached":
            return self.timeline.request(case,n,req,exchange)
        raise NextRequest(n,req)


@dataclass
class Job:
    row: dict
    public: dict
    rank: int
    premise: dict
    pending: NextRequest|None=None
    feature: dict|None=None
    paid: list=field(default_factory=list)


def known_charges(db,timeline,case):
    length=len(timeline.by_case[case])
    actual=db.db.execute("""SELECT stage,key AS request,checksum AS response,reserve,tokens FROM slots
        WHERE case_key=? AND ordinal<? AND status='complete' ORDER BY ordinal""",(case,length)).fetchall()
    assert len(actual)==length
    return [dict(x) for x in actual]


def phase(arm,rows,publics,exchanges,folder,timeline,model):
    book=timeline.physical
    prefix=PaidPrefix(timeline)
    allow_learning=arm not in ("no_learning","cost_only")
    update=allow_learning and (arm!="frozen48" or rows[0]["phase"]=="calibration")
    first_memory=model.export()
    base,done,seeds,jobs,trace={}, {}, {}, {}, []
    for row in rows:
        case=row["case"]
        _,_,seed=a.initial(row,publics[case],timeline,exchanges(case))
        seeds[case]=seed
    after_seed=timeline.totals()
    for rank,row in enumerate(rows):
        case=row["case"]
        value=a.run_case(row,publics[case],folder/case/"initial",timeline,exchanges(case),initial_only=True)
        base[case]=value
        if not seeds[case] or len(value["charges"])!=1:
            done[case]=value
            continue
        seed=seeds[case]
        speaker=a.b.registry(publics[case])[seed["step"]]["recorded_speaker"]
        desc=a.cached_features(a.p.literal(publics[case]),a.p.literal(seed),speaker)
        jobs[case]=Job(row,publics[case],rank,desc)
    initial_total=timeline.totals()

    def advance(case):
        job=jobs[case]
        try:
            verdict=a.run_case(job.row,job.public,folder/case/"native",prefix,exchanges(case),reopen=True)
        except NextRequest as pending:
            job.pending=pending
            job.feature=experience.request_facts(pending.request,job.premise,observe_grounding=arm!="without_grounding")
            return
        done[case]=verdict
        if update:
            changed=verdict["decision"]!=base[case]["decision"] and a.b.policy.bound(verdict["decision"],a.b.registry(job.public))
            model.teach(job.paid,bool(changed))
        del jobs[case]

    for case in list(jobs):
        advance(case)
    pending_reasons={}
    while jobs:
        remaining_calls=timeline.calls-timeline.count
        choices=[]
        pending_reasons={}
        for case,j in jobs.items():
            q=j.pending.request
            status=timeline.inspect(case,j.pending.ordinal,q)
            if status!="new":
                pending_reasons[case]=status
                continue
            if j.feature["minimum_calls"]>remaining_calls:
                pending_reasons[case]="cannot_complete_with_remaining_calls"
                continue
            rate=model.rate(j.feature,learn=allow_learning,cost_only=arm=="cost_only")
            prior=0 if arm!="finish_started" or j.paid else 1
            choices.append(((prior,-rate,j.rank),case))
        if not choices:
            break
        _,case=min(choices)
        j=jobs[case]
        req,n=j.pending.request,j.pending.ordinal
        raw=timeline.request(case,n,req,exchanges(case))
        cost=json.loads(raw)["usage"]["total_tokens"]
        j.paid.append((j.feature,cost))
        trace.append(dict(case=case,ordinal=n,request=req.key,stage=req.stage,bucket=j.feature["bucket"],tokens=cost))
        advance(case)
    outcomes={}
    for row in rows:
        case=row["case"]
        final=done.get(case,base[case])
        receipt=known_charges(book,timeline,case)
        uncertain=jobs.get(case)
        pending_status=(dict(stage=uncertain.pending.request.stage,request=uncertain.pending.request.key,
                             reason=pending_reasons[case]) if uncertain else None)
        outcomes[case]=dict(decision=final["decision"],citation=final["citation"],status=final["status"],
             initial=base[case]["decision"],charges=receipt,pending=pending_status,observed=final["observed"])
    a.record_ledger(outcomes,timeline.totals())
    return outcomes,dict(caps=dict(calls=timeline.calls,tokens=timeline.tokens),seeds=after_seed,base=initial_total,
        final=timeline.totals(),trace=trace,start_memory=first_memory,end_memory=model.export(),
        pending_stages=dict(Counter(j.pending.request.stage for j in jobs.values())),
        partially_funded=sum(bool(j.paid) for j in jobs.values()),completed=len(done))


def execute(arm,rows,publics,exchanges,folder,limits,binding):
    if arm not in ARMS:
        raise ValueError("Unknown frontier variant")
    memory=experience.RemainingValue()
    reports,out={},{}
    for split in previous.PHASES:
        batch=[r for r in rows if r["phase"]==split]
        if not batch:
            continue
        fraction={"frontier90":90,"frontier110":110}.get(arm,100)
        caps={k:v*fraction//100 for k,v in limits[split].items()}
        folder.mkdir(parents=True,exist_ok=True)
        physical=a.budget.CohortLedger(folder/(split+".sqlite"),caps["calls"],caps["tokens"],
               dict(binding=binding,split=split,arm=arm,order=a.e.core.digest([r["case"] for r in batch])))
        try:
            clock=a.budget.Timeline(physical)
            answers,reports[split]=phase(arm,batch,publics,exchanges,folder/split,clock,memory)
            assert clock.totals()==physical.totals()
            out.update(answers)
        finally:
            physical.close()
    return out,reports
