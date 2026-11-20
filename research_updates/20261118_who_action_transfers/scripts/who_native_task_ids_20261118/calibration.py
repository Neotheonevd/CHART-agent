"""Fit and ablate native component/planner experience with official-task isolation and exact resampling."""
import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from math import comb
from pathlib import Path
import sys
import tempfile

import metadata as ids
sys.path.insert(0,str(ids.HERE.parent/'who_stable_experience_20261118'))
import stable_trial as previous

s,a=ids.s,ids.a
core,memory=previous.base,previous.memory
load,save,sha=ids.load,ids.save,ids.sha
OUT=s.ROOT/'runs/who_native_clean_factorial184_20261118_01'


def groups(meta):
    held={r['family'] for r in meta if r['phase']=='evaluation'}
    warm=[r for r in meta if r['phase']=='calibration']
    clean=[r for r in warm if r['family'] not in held]
    counts=Counter(r['group'] for r in clean)
    control=set()
    for g,n in counts.items():
        choices=sorted((r for r in warm if r['group']==g),key=lambda r:sha256(('matched-count-v1|'+r['case']).encode()).hexdigest())
        control.update(r['case'] for r in choices[:n])
    return dict(original48=[r['case'] for r in warm],clean=[r['case'] for r in clean],
                matched_count=[r['case'] for r in warm if r['case'] in control])


def plan(meta,examples):
    subset=groups(meta)
    info={r['case']:(r['family'],r['group']) for r in meta}
    question={k:v[0] for k,v in info.items()}
    counts=Counter(info[k][1] for k in subset['clean'])
    na,nh=counts['Algorithm-Generated'],counts['Hand-Crafted']
    pops={mode:memory.exact_distribution(examples,info,na,nh,mode=='whole_calibration_questions')
          for mode in ('all_stratified_subsets','whole_calibration_questions')}
    raw_count=comb(24,na)*comb(24,nh)
    assert all(sum(v.values())==raw_count for v in pops['all_stratified_subsets'].values())
    policies={}
    for label,keys in subset.items():
        picked=[v for v in examples if v['case'] in keys]
        tables=core.engine.e.experience.fit(picked)
        engine=memory.fit(picked,question,'native')
        assert all(engine[g]=={k:tables[g][k] for k in ('head','hold_switch')} for g in engine)
        policies[label]=tables
    policies['relaxed']=core.relaxed([e for e in examples if e['case'] in subset['clean']])
    keys=sorted({k for pop in pops.values() for method in pop.values() for k in method})
    return dict(subsets=subset,quotas=dict(counts),populations=pops,states=policies,deployable_keys=keys)


def code():
    files=[Path(__file__).resolve(),Path(ids.__file__),Path(core.__file__),Path(memory.__file__),Path(core.engine.e.__file__)]
    return {f.relative_to(s.ROOT).as_posix():sha(f) for f in files}


def prepare():
    _,meta=ids.verify()
    train=load(core.OUT/'TRAINING.json')
    allocation=plan(meta,train['examples'])
    assert len(allocation['subsets']['clean'])==28
    OUT.mkdir(exist_ok=False)
    save(OUT/'CALIBRATION_PLAN.json',allocation)
    save(OUT/'PROTOCOL.json',dict(code=code(),n=184,ids_sha256=sha(ids.OUT/'FAMILIES.json'),calibration_plan_sha256=sha(OUT/'CALIBRATION_PLAN.json'),
        original_training_sha256=sha(core.OUT/'TRAINING.json'),primary='Hold the original 136 evaluation episodes fixed. From 48 calibration cases admit only those with no question_ID present in evaluation, then run all eight explanation contrast, planner routing and component veto interventions on true archived DeepSeek envelopes. Report training and inference costs. Compare default 48, same-format same-count calibration and a lower-vote-margin setting.',
        stability='Integrate over all subsets with the resulting clean calibration team quotas. Count learned states using the profile of votes contributed by each native upstream question. Compare the native update to removing planner and/or component changes that do not survive leave-one-question-family-out. Also evaluate the conditional population requiring whole calibration families. No official attribution labels are used to update any state.',
        exposure='Correction of a public question-identity assumption made in the text-matched experiment. All original-task metadata, populations and derived deployment states sealed before scoring. Same standard native scorer and per-case resource ceilings. Public development data; frozen historical team baseline and independent paid reproduction separately outstanding.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    rows,meta=ids.verify()
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['ids_sha256']==sha(ids.OUT/'FAMILIES.json') and p['original_training_sha256']==sha(core.OUT/'TRAINING.json')
    assert p['calibration_plan_sha256']==sha(OUT/'CALIBRATION_PLAN.json') and sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    return rows,meta


def run(audit):
    rows,meta=verify();training=load(core.OUT/'TRAINING.json');registered=load(OUT/'CALIBRATION_PLAN.json')
    if audit:
        assert all(sha(OUT/k)==h for k,h in load(OUT/'PREDICTIONS_FROZEN.json').items())
    pubs={r['case']:s.public_case(r) for r in rows}
    old=load(core.OUT/'PREDICTIONS.json')
    rec=[]
    with s.offline(),tempfile.TemporaryDirectory(dir=ids.HERE) as tmp:
        root=Path(tmp);sources=a.parent.parent.ProposalSources();bank=core.wire.PhysicalBytes(sources) if audit else sources
        with (core.wire.file_boundary() if audit else nullcontext()):
            examples=[]
            for r in rows:
                if r['phase']=='calibration':
                    item,charges=core.engine.bank(r,pubs[r['case']],root/'fit'/r['case'],bank)
                    assert charges==training['charges'][r['case']]
                    examples.append(item)
            assert examples==training['examples'] and plan(meta,examples)==registered
            states=registered['states']
            for r,ref in zip(rows,old,strict=True):
                case=r['case'];arms={};ledger={}
                configs={k:core.options(k,r['phase'],states) for k in core.ARMS}
                for key in registered['deployable_keys']:
                    configs['state_'+key]={} if r['phase']=='calibration' else dict(competition=True,routing=True,admission=True,state=memory.state_from_key(key))
                for arm,opts in configs.items():
                    logged=core.Recording(bank)
                    try:
                        answer=core.engine.one(r,pubs[case],root/arm/case,logged,**opts)
                    except core.MissingRequest:
                        result=dict(pending=logged.pending)
                    else:
                        assert core.same_accounting(logged.accepted,answer['seed_charge'],answer['charges'])
                        obs=answer['review'] or {}
                        result=dict(decision=answer['decision'],head=obs.get('head'),component_veto=bool(obs.get('held')))
                    for f in logged.accepted:
                        assert ledger.setdefault(f['request'],f)==f
                    assert len(logged.accepted)<=4 and sum(f['tokens'] for f in logged.accepted[1:])<=core.engine.io.POST_TOKENS
                    result['fees']=[f['request'] for f in logged.accepted];arms[arm]=result
                assert case==ref['case'] and arms['reference80']['decision']==ref['arms']['reference80']['decision']
                assert arms['reference80']['fees']==ref['arms']['reference80']['fees']
                assert all(ledger[k]==ref['receipts'][k] for k in arms['reference80']['fees'])
                rec.append(dict(case=case,group=r['group'],phase=r['phase'],base=arms['reference80']['decision'],receipts=ledger,arms=arms))
    if audit:
        assert rec==load(OUT/'PREDICTIONS.json')
        costs={}
        for arm in rec[0]['arms']:
            fees=[r['receipts'][k] for r in rec for k in r['arms'][arm]['fees']]
            used={f['request'] for f in fees}
            train_group=arm if arm in ('matched_count','original48') else 'clean'
            training_fees={f['request']:f['tokens'] for k in registered['subsets'][train_group] for seq in training['charges'][k].values() for f in seq}
            extra=set(training_fees)-used
            costs[arm]=dict(calls=len(fees),tokens=sum(f['tokens'] for f in fees),unresolved=sum('pending' in r['arms'][arm] for r in rec),
                training_group=train_group if not arm.startswith('state_') else None,
                training_calls=len(training_fees) if not arm.startswith('state_') else None,
                training_tokens=sum(training_fees.values()) if not arm.startswith('state_') else None,
                training_additional=len(extra) if not arm.startswith('state_') else None,
                training_additional_tokens=sum(training_fees[k] for k in extra) if not arm.startswith('state_') else None,
                component_vetoes=sum(r['arms'][arm].get('component_veto',False) for r in rec))
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(rows),arms_checked=len(costs),calibration_outcomes_rebuilt=len(examples),
            costs=costs,new_remote_calls=0,new_cost_cny=0,protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    else:
        save(OUT/'PREDICTIONS.json',rec)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PREDICTIONS.json','PROTOCOL.json','CALIBRATION_PLAN.json')})


def grade():
    rows,_=verify();rec=load(OUT/'PREDICTIONS.json');audit=load(OUT/'AUDIT.json');pop=load(OUT/'CALIBRATION_PLAN.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,v in zip(rec,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==v['case'];r['arms']['frozen76']=dict(decision=v['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    complete=[k for k,v in audit['costs'].items() if not v['unresolved']]
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,rec,(*complete,'frozen76'),'c1_p1_m1' if 'c1_p1_m1' in complete else 'reference80','frozen76')
    missing={}
    for arm in set(audit['costs'])-set(complete):
        decoded=official.exported(scorer,OUT,arm,rows,{r['case']:r['arms'][arm].get('decision') for r in rec})
        good=sum((v.get('predicted_agent'),v.get('predicted_step'))==tuple(gold[c]) for c,v in decoded.items())
        missing[arm]=dict(lower=good,upper=good+audit['costs'][arm]['unresolved'])
    mixtures={}
    for scope,methods in pop['populations'].items():
        mixtures[scope]={}
        for name,states in methods.items():
            outcomes=Counter();unresolved=0
            for key,num in states.items():
                arm='state_'+key
                if arm in complete:
                    outcomes[summary['all']['arms'][arm]['joint']]+=num
                else:
                    unresolved+=num
            mixtures[scope][name]=dict(count=sum(states.values()),score_counts=dict(outcomes),unresolved=unresolved)
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),mixtures=mixtures,missing_bounds=missing,
        official_scorer_sha256=pin,audit_sha256=sha(OUT/'AUDIT.json'),predictions_sha256=audit['predictions_sha256']))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()},mixtures['all_stratified_subsets']['native'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
