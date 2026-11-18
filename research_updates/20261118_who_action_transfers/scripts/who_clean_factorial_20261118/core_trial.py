"""Factorial ablation of actual review contracts and two fitted memories on question-disjoint training."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_task_family_20261118'))
import family_run as family
from archive_exchange import MissingRequest

a,s=family.a,family.s
wire=a.parent.parent.wire_audit
engine=wire.s
load,save,sha=s.load,s.save,s.sha
OUT=s.ROOT/'runs/who_clean_factorial184_20261118_02'
BITS=['c%d_p%d_m%d'%bits for bits in product((0,1),repeat=3)]
EXTRA=['reference80','original48','matched_count','relaxed_full','relaxed_no_planner','relaxed_no_component']
ARMS=BITS+EXTRA


def sets(rows,publics):
    keys={r['case']:family.policy.family(publics[r['case']]) for r in rows}
    eval_ids={keys[r['case']] for r in rows if r['phase']=='evaluation'}
    warm=[r for r in rows if r['phase']=='calibration']
    clean=[r for r in warm if keys[r['case']] not in eval_ids]
    controls=[]
    for group in sorted({r['group'] for r in warm}):
        source=[r for r in warm if r['group']==group]
        count=sum(r['group']==group for r in clean)
        ranked=sorted(source,key=lambda r:sha256(('matched-count-v1|'+r['case']).encode()).hexdigest())
        controls.extend(r['case'] for r in ranked[:count])
    return dict(original48=[r['case'] for r in warm],clean=[r['case'] for r in clean],
                matched_count=[r['case'] for r in warm if r['case'] in controls])


def code():
    files=[*HERE.glob('*.py'),Path(engine.__file__),Path(engine.e.__file__),Path(engine.e.experience.__file__),Path(family.policy.__file__)]
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in files}


def prepare():
    rows=family.old.verify()
    out=sets(rows,{r['case']:s.public_case(r) for r in rows})
    assert len(out['original48'])==48 and len(out['clean'])==len(out['matched_count'])==29
    OUT.mkdir(exist_ok=False)
    save(OUT/'TRAINING_IDS.json',out)
    save(OUT/'PROTOCOL.json',dict(n=len(rows),code=code(),training_ids_sha256=sha(OUT/'TRAINING_IDS.json'),arms=ARMS,
        design='Full two-by-two-by-two intervention on the historical per-case native 80/184 engine. c enables comparison of the two explanations in the actual final prompt and acceptance decision. p enables learned selection of direct versus fact review. m enables the learned component-level veto of alternative hypotheses. Separate evaluation explicitly disables direct review; this structural interaction is part of the mechanism. Each arm keeps the same seed and at most three follow-ups / 200000 post-seed tokens per case.',
        calibration='Fit using only the 29 original calibration cases whose exact question/reference never occurs among the 136 evaluation cases. For each admitted training case realize both native review heads and an independent, source-registered indexed diagnosis on actual DeepSeek envelopes. Count training requests and token costs separately and net of overlapping inference calls. All 48 calibration predictions stay at the same native baseline for every arm.',
        controls='Compare the original 48, the clean 29, and a frozen outcome-blind 29-case group-count-matched subset. Native update changes a head or veto at a two-vote margin. Secondary exploratory lower-margin rule requires at least three qualifying votes and an untied one-vote gap; separately remove each memory. Training uses diagnostic witnesses, never official attribution labels.',
        missing='No substitutions for missing archived responses. For an incomplete arm publish its completed prefixes, exact request keys and bounds, and omit a single full-cohort score. Do not count a missing historical wire as an empirically wrong answer.',
        scope='Public developmental replay, original 184 denominator and original evaluation 136 retained. Different resource unit than the 82/83 budgeted cohort allocator. No provider bill or fresh repeat claimed.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['training_ids_sha256']==sha(OUT/'TRAINING_IDS.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    rows=family.old.verify()
    return rows


def relaxed(examples):
    state=engine.e.experience.fit(examples)
    for group,v in state.items():
        native=engine.e.experience.default_head(group)
        other='direct' if native=='facts' else 'facts'
        votes=v['routing_votes']
        if sum(votes.values())>=3 and votes[other]>votes[native]:
            v['head']=other
        switches=v['switch_votes']
        if sum(switches.values())>=3 and switches['oppose']>switches['support']:
            v['hold_switch']=True
    return state


def options(arm,phase,states):
    if phase=='calibration' or arm=='reference80':
        return {}
    if arm in BITS:
        c,p,m=[bool(int(v[1])) for v in arm.split('_')]
        return dict(competition=c,routing=p,admission=m,state=states['clean'])
    if arm in ('original48','matched_count'):
        return dict(competition=True,routing=True,admission=True,state=states[arm])
    return dict(competition=True,routing=arm!='relaxed_no_planner',admission=arm!='relaxed_no_component',state=states['relaxed'])


class Recording:
    def __init__(self,backend):
        self.backend=backend
        self.accepted=[]
        self.pending=None

    def __call__(self,i,req):
        import json
        assert i==len(self.accepted)
        try:
            raw=self.backend(i,req)
        except MissingRequest:
            self.pending=dict(stage=req.stage,key=req.key,reserve=req.reserve)
            raise
        charge=dict(stage=req.stage,request=req.key,response=sha256(raw).hexdigest(),reserve=req.reserve,
                    tokens=json.loads(raw)['usage']['total_tokens'])
        self.accepted.append(charge)
        return raw


def same_accounting(actual,seed,following):
    # The original engine exposes only request, response, and tokens on the seed.
    # The independent transport also knows its stage and maximum reservation.
    return (bool(actual) and actual[0]['stage']=='seed'
            and {k:actual[0][k] for k in seed}==seed and actual[1:]==following)


def execute(rows,publics,backend,root):
    groups=sets(rows,publics)
    examples={}
    bank_fees={}
    for r in rows:
        case=r['case']
        if case in groups['original48']:
            example,fees=engine.bank(r,publics[case],root/'training'/case,backend)
            examples[case]=example
            bank_fees[case]=fees
    states={k:engine.e.experience.fit([examples[c] for c in ids]) for k,ids in groups.items()}
    states['relaxed']=relaxed([examples[c] for c in groups['clean']])
    records=[]
    for r in rows:
        case=r['case']
        reg={}
        arms={}
        for arm in ARMS:
            rec=Recording(backend)
            try:
                answer=engine.one(r,publics[case],root/arm/case,rec,**options(arm,r['phase'],states))
            except MissingRequest:
                pick=dict(pending=rec.pending)
            else:
                assert same_accounting(rec.accepted,answer['seed_charge'],answer['charges'])
                info=answer['review'] or {}
                pick=dict(decision=answer['decision'],status=answer['status'],head=info.get('head'),context=info.get('context'),
                          component_veto=bool(info.get('held')),routed=bool(info.get('head') and info.get('head')!=info.get('fixed_head')))
            assert 1<=len(rec.accepted)<=4 and sum(f['tokens'] for f in rec.accepted[1:])<=engine.io.POST_TOKENS
            for fee in rec.accepted:
                assert fee['request'] not in reg or reg[fee['request']]==fee
                reg[fee['request']]=fee
            pick['fees']=[f['request'] for f in rec.accepted]
            arms[arm]=pick
        records.append(dict(case=case,phase=r['phase'],group=r['group'],base=arms['reference80']['decision'],receipts=reg,arms=arms))
    return records,dict(groups=groups,states=states,examples=list(examples.values()),charges=bank_fees)


def run(audit):
    rows=verify()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    pubs={r['case']:s.public_case(r) for r in rows}
    reference=load(engine.OUT/'PREDICTIONS.json')
    old_fit=load(engine.OUT/'CALIBRATION.json')
    with s.offline(),tempfile.TemporaryDirectory(dir=HERE) as temp:
        bank=a.parent.parent.ProposalSources()
        backend=wire.PhysicalBytes(bank) if audit else bank
        with (wire.file_boundary() if audit else nullcontext()):
            records,train=execute(rows,pubs,backend,Path(temp))
    assert train['groups']==load(OUT/'TRAINING_IDS.json') and old_fit['state']==train['states']['original48']
    assert old_fit['examples']==train['examples'] and old_fit['charges']==train['charges']
    for r,ref in zip(records,reference,strict=True):
        assert r['case']==ref['case']
        for name,prior in [('reference80','retained80'),('original48','learned')]:
            cell=r['arms'][name];previous=ref['arms'][prior]
            assert cell['decision']==previous['decision']
            assert same_accounting([r['receipts'][k] for k in cell['fees']],previous['seed_charge'],previous['charges'])
    if audit:
        assert records==load(OUT/'PREDICTIONS.json') and train==load(OUT/'TRAINING.json')
        costs={}
        for arm in ARMS:
            fees=[r['receipts'][k] for r in records for k in r['arms'][arm]['fees']]
            consume={f['request'] for f in fees}
            subset='original48' if arm=='original48' else 'matched_count' if arm=='matched_count' else 'clean'
            fitted={f['request']:f['tokens'] for case in train['groups'][subset] for seq in train['charges'][case].values() for f in seq}
            novel=set(fitted)-consume
            costs[arm]=dict(inference_calls=len(fees),inference_tokens=sum(f['tokens'] for f in fees),
                training_unique_calls=len(fitted),training_tokens=sum(fitted.values()),training_additional_to_inference=len(novel),
                training_tokens_additional_to_inference=sum(fitted[k] for k in novel),missing=sum('pending' in r['arms'][arm] for r in records),
                native_heads=dict(Counter(r['arms'][arm].get('head') or 'none' for r in records)),
                component_vetoes=sum(r['arms'][arm].get('component_veto',False) for r in records))
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(records),published_baselines_rebuilt=2,training_cases_rebuilt=48,
               checked_case_arms=len(ARMS)*len(records),costs=costs,new_remote_calls=0,new_cost_cny=0,
               predictions_sha256=sha(OUT/'PREDICTIONS.json'),protocol_sha256=sha(OUT/'PROTOCOL.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'TRAINING.json',train)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PREDICTIONS.json','PROTOCOL.json','TRAINING.json','TRAINING_IDS.json')})


def grade():
    rows=verify();audit=load(OUT/'AUDIT.json');rec=load(OUT/'PREDICTIONS.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,v in zip(rec,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==v['case']
        r['arms']['frozen76']=dict(decision=v['arms']['frozen76']['decision'])
    sys.path.insert(0,str(engine.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    complete=[k for k in ARMS if not audit['costs'][k]['missing']]
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,rec,(*complete,'frozen76'),
        'c1_p1_m1' if 'c1_p1_m1' in complete else 'reference80','frozen76')
    bounds={}
    for k in set(ARMS)-set(complete):
        decoded=official.exported(scorer,OUT,k,rows,{r['case']:r['arms'][k].get('decision') for r in rec})
        known=sum((d.get('predicted_agent'),d.get('predicted_step'))==tuple(gold[c]) for c,d in decoded.items())
        missing=audit['costs'][k]['missing']
        bounds[k]=dict(known_joint=known,missing=missing,lower=known,upper=known+missing)
    for name,v in summary.items():
        cohort=[r for r in data.values() if name in ('all',r['phase'],r['group'])]
        v['vs80']={arm:official.pairs(cohort,arm,'reference80') for arm in complete}
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),missing_bounds=bounds,official_scorer_sha256=pin,
        audit_sha256=sha(OUT/'AUDIT.json'),predictions_sha256=audit['predictions_sha256']))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()},bounds,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
