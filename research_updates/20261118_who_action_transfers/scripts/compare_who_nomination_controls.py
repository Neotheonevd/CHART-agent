"""Conditional coverage nulls with identical per-case shortlist sizes and sender strata."""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
import tempfile


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'who_retrospective_20261118'))
import correction_trial as conditioned

s,a=conditioned.s,conditioned.a
load,sha,save=s.load,s.sha,s.save
BASE=conditioned.OUT
OUT=s.ROOT/'runs/who_correction_coverage_controls184_20261118_01'
STRATA=('all_authors','same_actor','same_actor_time')


def alternatives(public,record,depth):
    candidates=record['arms']['grounded']['nominees'][:depth]
    if not candidates:
        return dict(nominees=[],pools={kind:[] for kind in STRATA},cutoff=None)
    steps={c['step'] for c in candidates}
    bounds=[e['challenge']['step'] for e in record['proof']['cited_edges'] if e['origin']['step'] in steps]
    cutoff=max(bounds)
    authored=[i for i,event in enumerate(public['history'][:cutoff]) if conditioned.policy.is_authored(event) and event['content'].strip()]
    assert steps<=set(authored)
    cards=a.b.registry(public)
    pools={}
    for scheme in STRATA:
        strata={}
        for position,i in enumerate(authored):
            who=cards[i]['recorded_speaker']
            k=() if scheme=='all_authors' else (who,) if scheme=='same_actor' else (who,3*position//len(authored))
            stratum=strata.setdefault(k,dict(steps=[],draws=0))
            stratum['steps'].append(i);stratum['draws']+=int(i in steps)
        pools[scheme]=[v for v in strata.values() if v['draws']]
        assert sum(v['draws'] for v in pools[scheme])==len(steps)
    return dict(nominees=candidates,pools=pools,cutoff=cutoff)


def prepare():
    rows=conditioned.verify();reports=load(BASE/'PREDICTIONS.json')
    assert sha(BASE/'PREDICTIONS.json')==load(BASE/'AUDIT.json')['predictions_sha256']
    path=Path(__file__)
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/'PROTOCOL.json',dict(n=len(rows),code_sha256=sha(path),predictions_sha256=sha(BASE/'PREDICTIONS.json'),
        designed_after_graph_score=True,depths=[1,3],strata=list(STRATA),
        eligibility='In each case and depth, condition on the number of source nominees and the last published feedback endpoint for them. Eligible steps are authored nonempty steps before that endpoint. Preserve either no further condition, the exact counts by registered speaker, or those counts by speaker and temporal third among eligible steps.',
        fixed_controls='For the speaker-matched groups, choose the closest preceding steps or the earliest steps with exactly the same quotas. The null draws distinct steps uniformly within each group and independently across cases. Compute the exact Poisson-binomial distribution of total official-joint coverage; this measures candidate retrieval only.',
        scope='Post hoc diagnostic on these same public development cases. Neither the retrieval policy nor the model reads these nulls, attribution labels or selected IDs. Does not estimate final attribution accuracy or a causal repair.') )
    plans=[]
    for r,record in zip(rows,reports,strict=True):
        assert r['case']==record['case']
        pub=s.public_case(r)
        plans.append(dict(case=r['case'],phase=r['phase'],group=r['group'],
            by_depth={str(d):alternatives(pub,record,d) for d in (1,3)}))
    save(OUT/'PLANS.json',plans)
    save(OUT/'FROZEN.json',{n:sha(OUT/n) for n in ('PROTOCOL.json','PLANS.json')})


def distribution(probabilities,observed):
    weights=[Fraction(1)]
    for p in probabilities:
        if not p:continue
        weights=[*weights,Fraction(0)]
        for j in range(len(weights)-1,0,-1):
            weights[j]=weights[j]*(1-p)+weights[j-1]*p
        weights[0]*=(1-p)
    assert sum(weights)==1
    acc=Fraction(0);lo=hi=None
    for j,w in enumerate(weights):
        acc+=w
        if lo is None and acc>=Fraction(1,40):lo=j
        if hi is None and acc>=Fraction(39,40):hi=j
    return dict(expected=float(sum(probabilities)),central_95=[lo,hi],p_at_least_observed=float(sum(weights[observed:])))


def grade():
    assert all(sha(OUT/k)==v for k,v in load(OUT/'FROZEN.json').items())
    protocol=load(OUT/'PROTOCOL.json');assert protocol['code_sha256']==sha(Path(__file__)) and protocol['predictions_sha256']==sha(BASE/'PREDICTIONS.json')
    rows=conditioned.verify();reports=load(BASE/'PREDICTIONS.json');plans=load(OUT/'PLANS.json')
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    parser,scorer=official.parser()
    sources={r['case']:r for r in load(official.s.B.FACTS/'COHORT.json')}
    old=load(conditioned.PARENT/'FAILURE_COVERAGE.json')['per_case']
    gold={};targets={}
    for r,plan,record in zip(rows,plans,reports,strict=True):
        cid=r['case'];pub=s.public_case(r);assert cid==plan['case']==record['case']
        assert plan['by_depth']=={str(d):alternatives(pub,record,d) for d in (1,3)}
        assert sha(sources[cid]['source'])==sources[cid]['source_sha256']
        gold[cid]=parser.read_actual_data(sources[cid]['source']);step=int(gold[cid][1]);cards=a.b.registry(pub)
        targets[cid]=dict(agent=cards[step]['recorded_speaker'],step=step) if step in cards else None
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        parsed=official.exported(parser,Path(tmp),'target_registration_only',rows,targets)
    audit={};existing=load(BASE/'COVERAGE.json')['arms']['grounded']['ranks']
    for plan in plans:
        cid=plan['case'];g=parsed[cid]
        target=targets[cid]['step'] if (g.get('predicted_agent'),g.get('predicted_step'))==gold[cid] else None
        audit[cid]={}
        for d,v in plan['by_depth'].items():
            hit=target in [c['step'] for c in v['nominees']]
            assert hit==bool(existing[cid] and existing[cid]<=int(d))
            probs={}
            for scheme,pools in v['pools'].items():
                p=sum((Fraction(x['draws'],len(x['steps'])) for x in pools if target in x['steps']),Fraction(0))
                probs[scheme]=[p.numerator,p.denominator]
            pools=v['pools']['same_actor']
            audit[cid][d]=dict(hit=hit,probabilities=probs,eligible=bool(v['nominees']),
                earliest=any(target in g['steps'][:g['draws']] for g in pools),
                closest=any(target in g['steps'][-g['draws']:] for g in pools))
    selections={'all':list(audit),'reference82_misses':list(old),
                'earlier_uncovered':[cid for cid,v in old.items() if not v['correct_proposed_in_earlier_pool']],
                'earlier_covered':[cid for cid,v in old.items() if v['correct_proposed_in_earlier_pool']],
                **{g:[r['case'] for r in rows if g in (r['group'],r['phase'])] for g in ['evaluation','calibration','Algorithm-Generated','Hand-Crafted']}}
    summaries={}
    for name,ids in selections.items():
        summaries[name]={}
        for depth in ('1','3'):
            subset=[audit[cid][depth] for cid in ids];total=sum(x['hit'] for x in subset)
            nulls={k:distribution([Fraction(*x['probabilities'][k]) for x in subset],total) for k in STRATA}
            fixed={k:dict(correct=sum(x[k] for x in subset),graph_only=sum(x['hit'] and not x[k] for x in subset),
                simple_only=sum(x[k] and not x['hit'] for x in subset)) for k in ('earliest','closest')}
            summaries[name][depth]=dict(n=len(ids),with_candidates=sum(v['eligible'] for v in subset),observed=total,nulls=nulls,controls=fixed)
    save(OUT/'RESULT.json',dict(passed=True,scorer_sha256=scorer,plans_sha256=sha(OUT/'PLANS.json'),
        official_primary_ranks_verified=len(rows),summary=summaries,per_case=audit,remote_calls=0))
    print(summaries['earlier_uncovered']['3'])


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('prepare','score'))
    (prepare if cli.parse_args().stage=='prepare' else grade)()
