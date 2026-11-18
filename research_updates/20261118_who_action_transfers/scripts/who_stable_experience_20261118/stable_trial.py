"""Exactly integrate calibration-set composition and replay each distinct deployed review policy."""
import argparse
from collections import Counter
from contextlib import nullcontext
from math import comb
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_clean_factorial_20261118'))
import core_trial as base
from selective_worktree_rules import who_stable_experience as memory

a,s=base.a,base.s
load,sha,save=s.load,s.sha,s.save
OUT=s.ROOT/'runs/who_stable_experience184_20261118_01'


def codes():
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in [*HERE.glob('*.py'),Path(memory.__file__),Path(base.__file__)]}


def population(rows,publics,training):
    meta={r['case']:(base.family.policy.family(publics[r['case']]),r['group']) for r in rows}
    clean=set(training['groups']['clean'])
    counts=Counter(meta[k][1] for k in clean)
    na,nh=counts['Algorithm-Generated'],counts['Hand-Crafted']
    seeds=training['examples']
    counts_all=Counter(meta[r['case']][1] for r in seeds)
    volumes={mode:memory.exact_distribution(seeds,meta,na,nh,mode=='keep_calibration_twins_together')
             for mode in ('all_stratified_subsets','keep_calibration_twins_together')}
    total=comb(counts_all['Algorithm-Generated'],na)*comb(counts_all['Hand-Crafted'],nh)
    assert all(sum(v.values())==total for v in volumes['all_stratified_subsets'].values())
    states=sorted({k for v in volumes.values() for q in v.values() for k in q})
    return dict(quotas=dict(counts),unconstrained_subsets=total,distributions=volumes,distinct_deployments=states)


def prepare():
    rows=base.verify()
    training=load(base.OUT/'TRAINING.json')
    pubs={r['case']:s.public_case(r) for r in rows}
    data=population(rows,pubs,training)
    OUT.mkdir(exist_ok=False)
    save(OUT/'POPULATION.json',data)
    save(OUT/'PROTOCOL.json',dict(n=len(rows),code=codes(),training_sha256=sha(base.OUT/'TRAINING.json'),
        parent_predictions_sha256=sha(base.OUT/'PREDICTIONS.json'),population_sha256=sha(OUT/'POPULATION.json'),
        design='A follow-up designed after one count-matched 29-case sample lowered the full score to 76. Use every subset of the original calibration set with 20 algorithm-generated and nine hand-crafted trajectories. A second population conditions on keeping the two duplicate pairs in that calibration set together. Count calibration sets exactly with integer dynamic programming; do not run or claim billions of independent model evaluations.',
        policy='Update a review contract or activate a switch veto using the existing two-net-vote rule. For the proposed stability rule, accept the same update only if it still reaches the native threshold after dropping any single exact-question family in the selected sample. Ablate the stability requirement separately for planner and component memory. Witness votes come from two native final reviewers and an indexed source-registered diagnosis; no official labels in fitting.',
        inference='Enumerate distinct deployable policies from label-free calibration data before reading the official scores. Execute each through the existing native model-facing workflow on all 184 cases, unchanged 48 calibration outcomes and 136 subsequent cases. Register actual missing historical requests if any. Weight each observed outcome by its exact number of calibration sets. Report the fixed-test conditional distribution, not a new unseen-set interval, a bootstrap over test questions, or a provider billing estimate.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    doc=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256'] and doc['code']==codes()
    assert doc['population_sha256']==sha(OUT/'POPULATION.json') and doc['training_sha256']==sha(base.OUT/'TRAINING.json')
    assert doc['parent_predictions_sha256']==sha(base.OUT/'PREDICTIONS.json')
    return base.verify()


def run(audit):
    rows=verify();pubs={r['case']:s.public_case(r) for r in rows};pop=load(OUT/'POPULATION.json')
    if audit:
        assert all(sha(OUT/k)==h for k,h in load(OUT/'PREDICTIONS_FROZEN.json').items())
    train=load(base.OUT/'TRAINING.json')
    meta={r['case']:base.family.policy.family(pubs[r['case']]) for r in rows}
    deploy={k:memory.state_from_key(k) for k in pop['distinct_deployments']}
    truth=load(base.OUT/'PREDICTIONS.json')
    assert '000000' in deploy
    records=[]
    with s.offline(),tempfile.TemporaryDirectory(dir=HERE) as scratch:
        root=Path(scratch)
        bank=a.parent.parent.ProposalSources()
        backend=base.wire.PhysicalBytes(bank) if audit else bank
        with (base.wire.file_boundary() if audit else nullcontext()):
            rebuilt=[]
            for r in rows:
                if r['phase']=='calibration':
                    example,fees=base.engine.bank(r,pubs[r['case']],root/'train'/r['case'],backend)
                    assert fees==train['charges'][r['case']]
                    rebuilt.append(example)
            assert rebuilt==train['examples']
            assert pop==population(rows,pubs,dict(train,examples=rebuilt))
            for label,ids in train['groups'].items():
                examples=[r for r in rebuilt if r['case'] in ids]
                fit=memory.fit(examples,meta,'native')
                assert all(fit[g]=={k:train['states'][label][g][k] for k in ('head','hold_switch')} for g in fit)
            for r,prior in zip(rows,truth,strict=True):
                case=r['case'];arms={};fees={}
                for key,state in deploy.items():
                    capture=base.Recording(backend)
                    try:
                        answer=base.engine.one(r,pubs[case],root/key/case,capture,**({} if r['phase']=='calibration' else
                            dict(competition=True,routing=True,admission=True,state=state)))
                    except base.MissingRequest:
                        result=dict(pending=capture.pending)
                    else:
                        assert base.same_accounting(capture.accepted,answer['seed_charge'],answer['charges'])
                        result=dict(decision=answer['decision'],status=answer['status'])
                    for f in capture.accepted:
                        assert fees.setdefault(f['request'],f)==f
                    result['fees']=[f['request'] for f in capture.accepted]
                    arms['state_'+key]=result
                base_arm=arms['state_000000']
                assert case==prior['case'] and base_arm['decision']==prior['arms']['reference80']['decision']
                assert base_arm['fees']==prior['arms']['reference80']['fees']
                assert all(fees[k]==prior['receipts'][k] for k in base_arm['fees'])
                records.append(dict(case=case,phase=r['phase'],group=r['group'],base=base_arm['decision'],receipts=fees,arms=arms))
    if audit:
        assert records==load(OUT/'PREDICTIONS.json')
        costs={}
        for key in deploy:
            arm='state_'+key
            receipts=[r['receipts'][k] for r in records for k in r['arms'][arm]['fees']]
            costs[arm]=dict(calls=len(receipts),tokens=sum(f['tokens'] for f in receipts),unresolved=sum('pending' in r['arms'][arm] for r in records))
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(records),checked_deployments=len(deploy),verified_training_examples=len(rebuilt),
            costs=costs,protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json'),new_remote_calls=0,new_cost_cny=0))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PREDICTIONS.json','PROTOCOL.json','POPULATION.json')})


def grade():
    rows=verify();records=load(OUT/'PREDICTIONS.json');pop=load(OUT/'POPULATION.json');audit=load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,old in zip(records,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==old['case']
        r['arms']['frozen76']=dict(decision=old['arms']['frozen76']['decision'])
    sys.path.insert(0,str(base.engine.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    complete=[arm for arm,v in audit['costs'].items() if not v['unresolved']]
    data,_,_,pin,summary=official.benchmark(OUT,rows,records,(*complete,'frozen76'),'state_000000','frozen76')
    mixtures={}
    for scope,t in pop['distributions'].items():
        mixtures[scope]={}
        for method,freq in t.items():
            totals=Counter();den=sum(freq.values());missing=0
            for key,count in freq.items():
                arm='state_'+key
                if arm in complete:
                    totals[summary['all']['arms'][arm]['joint']]+=count
                else:
                    missing+=count
            mixtures[scope][method]=dict(n_subsets=den,score_frequencies=dict(totals),unresolved_subsets=missing,
                expected_joint_numerator=sum(n*count for n,count in totals.items()),expected_joint_denominator=den if not missing else None)
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),mixtures=mixtures,official_scorer_sha256=pin,
        predictions_sha256=audit['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()},mixtures['all_stratified_subsets'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
