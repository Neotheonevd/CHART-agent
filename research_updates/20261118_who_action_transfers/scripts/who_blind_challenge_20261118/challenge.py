"""Allocate a real existing-model blind diagnosis at the candidate dispute, with both caps charged."""
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_retrospective_20261118'))
import retrospective as prior
from selective_worktree_rules import who_blind_challenge as rule

prev,a,s=prior.previous,prior.a,prior.s
CONDITIONS=('learned20','frozen20','indexed20','original20','indexed10','available82','economic80','supplement82')
CONTROLS={f'learned20_{mode}':mode for mode in rule.MODES if mode!='full'}


class TracedTimeline(a.budget.Timeline):
    def __init__(self,book):
        super().__init__(book)
        self.transactions={}

    def request(self,case,n,req,exchange):
        raw=super().request(case,n,req,exchange)
        cell=self.transactions.setdefault(case,{})
        if n not in cell:
            cell[n]=(req,raw)
        else:
            assert cell[n][0].key==req.key and cell[n][1]==raw
        return raw


class NativeAllowance:
    def __init__(self,clock,calls,tokens):
        self.clock,self.calls,self.tokens=clock,calls,tokens

    def inspect(self,case,n,req):
        status=self.clock.inspect(case,n,req)
        if status!='new':
            return status
        if self.clock.count>=self.calls:
            return 'call_cap'
        return 'token_cap' if self.clock.used+req.reserve>self.tokens else 'new'

    def request(self,case,n,req,exchange):
        status=self.inspect(case,n,req)
        if status not in ('new','cached'):
            raise a.io.BudgetStop(status)
        return self.clock.request(case,n,req,exchange)

    def totals(self):
        return self.clock.totals()


@lru_cache(maxsize=256)
def patient(public_json,seed_json):
    import json
    public,seed=json.loads(public_json),json.loads(seed_json)
    cards=a.b.registry(public)
    edges=prior.policy.sources(public,cards,seed)
    prior.check_citations(public,edges)
    return rule.candidates(edges)


def parse_answer(public,row,stage,raw,req):
    import hashlib,json
    wire=json.loads(raw)
    reason=wire['choices'][0]['message']['content']
    cards=a.b.registry(public)
    parsed=a.io.parse_plain(reason,row['filename'])
    coord=a.b.policy.independent_nomination.register(parsed,cards)
    clean=a.b.policy.independent_nomination.rationale(reason)
    offer=a.b.policy.offer(public['history'],cards,coord['step'],clean,stage) if coord else None
    action=None
    if offer:
        v=offer['action'];action=prior.policy.locator(public['history'],coord['step'],v['start'],v['end'])
        assert action['sha256']==offer['source_sha256']
    fee=dict(stage=stage,request=req.key,response=hashlib.sha256(raw).hexdigest(),reserve=req.reserve,tokens=wire['usage']['total_tokens'])
    return dict(coord=coord,action=action,fee=fee)


def quote(clock,case,req):
    for i,(old,_) in clock.transactions[case].items():
        if old.stage==req.stage:
            if old.key!=req.key:
                raise a.io.UnresolvedExchange('Paid view differs from current independently prepared request')
            return i,'cached'
    ordinal=len(clock.transactions[case])
    return ordinal,clock.inspect(case,ordinal,req)


def phase(cond,rows,publics,exchanges,folder,clock,old_caps,native_memory,learning):
    seeds={}
    for r in rows:
        c=r['case']
        _,_,seeds[c]=a.initial(r,publics[c],clock,exchanges(c))
    after_seed=clock.totals()
    hold=20 if cond.endswith('20') else 10 if cond=='indexed10' else 0
    allowance={k:old_caps[k]-(old_caps[k]-after_seed[k])*hold//100 for k in ('calls','tokens')}
    soft=NativeAllowance(clock,**allowance)
    parent_arm='efficient80' if cond=='economic80' else 'online'
    base,native=a.execute_phase(parent_arm,rows,publics,exchanges,folder,soft,native_memory)
    assert native['final']==clock.totals()
    jobs={};pairs={};initial_memory=learning.snapshot();trace=[]
    answer={};skips={}
    for pos,row in enumerate(rows):
        cid=row['case'];pub=publics[cid]
        pairs[cid]=patient(a.p.literal(pub),a.p.literal(seeds[cid]))
        current=base[cid]['decision'];inc=current['step'] if current else None
        alternatives={p[k] for p in pairs[cid] for k in ('origin','reporter') if p[k]!=inc}
        if not alternatives:
            skips[cid]='no_competing_step';continue
        forms=rule.VIEWS if cond.startswith(('learned','frozen')) else ('original',) if cond=='original20' else ('indexed',)
        requests={v:a.io.Request.build(v,a.io.public_messages(pub,row['group'],v)) for v in forms}
        weight=max(p['weight'] for p in pairs[cid] if any(p[k]!=inc for k in ('origin','reporter')))
        fits={v:q for v,q in requests.items() if quote(clock,cid,q)[1] in ('new','cached')}
        if not fits:
            skips[cid]='no_funded_slot';continue
        free=any(quote(clock,cid,q)[1]=='cached' for q in fits.values())
        priority=Fraction(weight,max(1,min(q.reserve for q in fits.values())))
        jobs[cid]=((not free,-priority,pos),row,requests)
    may_learn=cond in ('learned20','frozen20') and (cond!='frozen20' or rows[0]['phase']=='calibration')
    for cid,(_,row,requests) in sorted(jobs.items(),key=lambda item:item[1][0]):
        feasible={v:quote(clock,cid,q) for v,q in requests.items()}
        admitted={v:loc for v,loc in feasible.items() if loc[1] in ('new','cached')}
        if not admitted:
            skips[cid]='no_remaining_quota';continue
        reuse={v:loc for v,loc in admitted.items() if loc[1]=='cached'}
        options=reuse or admitted
        kind=pairs[cid][0]['kind']
        view=learning.choose(kind,{v:requests[v].reserve for v in options},may_learn) if cond in ('learned20','frozen20') else next(iter(options))
        ordinal,disposition=options[view];req=requests[view]
        raw=clock.request(cid,ordinal,req,exchanges(cid))
        assessment=parse_answer(publics[cid],row,view,raw,req)
        fee=assessment['fee']
        current=base[cid]['decision'];validated=rule.decide(current,pairs[cid],assessment)!=current
        if may_learn:
            learning.observe(kind,view,validated,fee)
        answer[cid]=assessment
        trace.append(dict(case=cid,stage=view,ordinal=ordinal,disposition=disposition,request=req.key,
            stratum=kind,validated_switch=validated,reported_tokens=fee['tokens']))
    results={}
    for row in rows:
        cid=row['case'];b=base[cid];assess=answer.get(cid)
        fees=list(b['charges'])
        if assess and all(f['stage']!=assess['fee']['stage'] for f in fees):
            fees.append(assess['fee'])
        assert [(f['stage'],f['request'],f['tokens']) for f in fees]==clock.by_case[cid]
        actions={mode:rule.decide(b['decision'],pairs[cid],assess,mode) for mode in rule.MODES}
        results[cid]=dict(decision=actions['full'],incumbent=b['decision'],modes=actions,pairs=pairs[cid],vote=assess,
                         reason=skips.get(cid,'funded_challenge'),charges=fees)
    a.record_ledger(results,clock.totals())
    return results,dict(seeds=after_seed,allocated_to_native=allowance,after_native=native['final'],
        final=clock.totals(),trace=trace,start_memory=initial_memory,end_memory=learning.snapshot())


def execute(cond,rows,publics,exchanges,folder,caps,binding):
    if cond not in CONDITIONS:
        raise ValueError('Unknown budget configuration')
    outputs={};logs={};memory=rule.Experience();native_memory=a.policy.Experience()
    folder.mkdir(parents=True,exist_ok=True)
    for split in prev.PHASES:
        part=[r for r in rows if r['phase']==split]
        if not part:
            continue
        limit=caps[split]
        outer=(dict(calls=limit['calls']+len(part),tokens=2*limit['tokens']) if cond=='supplement82' else limit)
        ledger=a.budget.CohortLedger(folder/(split+'.sqlite'),outer['calls'],outer['tokens'],
            dict(binding=binding,arm=cond,split=split,order=a.e.core.digest([r['case'] for r in part])))
        try:
            clock=TracedTimeline(ledger)
            out,logs[split]=phase(cond,part,publics,exchanges,folder/split,clock,limit,native_memory,memory)
            assert clock.totals()==ledger.totals() and all(clock.totals()[k]<=outer[k] for k in ('calls','tokens'))
            outputs.update(out)
        finally:
            ledger.close()
    return outputs,logs
