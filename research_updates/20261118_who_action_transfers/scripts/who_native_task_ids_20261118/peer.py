"""Match historical operations by a verified public task ID while requiring new within-trace evidence."""
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack,closing,nullcontext
from pathlib import Path
import sqlite3
import sys
import tempfile

import metadata as ids

parent=ids.family;run=parent.runner;a,s=ids.a,ids.s
load,save,sha=ids.load,ids.save,ids.sha
OUT=s.ROOT/'runs/who_native_peer184_20261118_02'


def code():
    return {f.relative_to(s.ROOT).as_posix():sha(f) for f in (Path(__file__).resolve(),Path(ids.__file__),Path(run.__file__),Path(run.policy.__file__))}


def prepare():
    ids.verify();OUT.mkdir(exist_ok=False)
    save(OUT/'PROTOCOL.json',dict(code=code(),n=184,identities=sha(ids.OUT/'FAMILIES.json'),previous_predictions=sha(parent.OUT/'PREDICTIONS.json'),
        arms=list(run.ARMS),design='Rerun the exact earlier source-retrieval experiment with donor identity supplied by the official question_ID, including the three same-ID/different-wording pairs. No threshold, operation family, ordering, budget or registration change. This optional memory setting sees the completed donor trace and its model diagnosis. The standard single-trace references do not use any task identifier.',
        scoring='Report all 184 plus the 20/116 evaluation breakdown and original-question-balanced scores. Attribute no independent new-test claim to public data. Distinguish chronological access to 45 earlier traces from the 20 calibration-to-evaluation twins. Compare original rankings and full matched no-donor predictions.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    rows,meta=ids.verify();p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['identities']==sha(ids.OUT/'FAMILIES.json') and p['previous_predictions']==sha(parent.OUT/'PREDICTIONS.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    return rows,{r['case']:r['family'] for r in meta}


def execute(rows,pubs,jobs,folder,identity,binding,caps):
    corrected,schedule=run.deploy.execute(rows,pubs,jobs,folder,caps,binding)
    def deny(*args):
        raise AssertionError('Recovered native budget ledger requested transport')
    native,restored=a.execute('online',rows,pubs,lambda _:deny,folder,caps,work_identity=binding)
    assert schedule==restored
    items={};completed=[]
    with ExitStack() as stack:
        books={k:stack.enter_context(closing(sqlite3.connect((folder/(k+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True))) for k in schedule}
        for i,r in enumerate([r for phase in ('calibration','evaluation') for r in rows if r['phase']==phase]):
            case=r['case'];pub=pubs[case];fees=corrected[case]['charges']
            assert fees==native[case]['charges']
            seed=parent.old.entry.admitted_seed(books[r['phase']],r,pub,fees[0])
            trace=run.policy.Trace(pub,a.b.registry(pub));trace.family=identity[case]
            old=native[case]['decision'];recent=corrected[case]['decision']
            arms,marks=run.one(r,pub,trace,seed,old,recent,completed)
            assert all(m['donor_position']<i for m in marks.values() if m.get('donor'))
            items[case]=dict(case=case,phase=r['phase'],group=r['group'],family=trace.family,order=i,base=recent,arms=arms,charges=fees,proposals=marks)
            completed.append(run.Prior(case,r['group'],r['phase'],i,trace,recent,run.policy.source_windows(trace,recent,seed)))
    return [items[r['case']] for r in rows]


def infer(audit):
    rows,identity=verify();pubs={r['case']:s.public_case(r) for r in rows};wire=a.parent.parent.wire_audit
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    old=load(parent.OUT/'PREDICTIONS.json')
    binding=sha(parent.old.parent.PARENT/'PROTOCOL.json')
    caps=parent.old.parent.prev.base_caps()
    with s.offline(),tempfile.TemporaryDirectory(dir=ids.HERE) as tmp:
        src=a.parent.parent.ProposalSources();bank=wire.PhysicalBytes(src) if audit else src
        with (wire.file_boundary() if audit else nullcontext()):
            records=execute(rows,pubs,lambda _:bank,Path(tmp),identity,binding,caps)
    for r,v in zip(records,old,strict=True):
        assert r['case']==v['case'] and r['charges']==v['charges']
        for k in ('reference82','reference83','recipient_alone','recipient_within_actor'):
            assert r['arms'][k]==v['arms'][k]
    if audit:
        assert records==load(OUT/'PREDICTIONS.json')
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(records),calls=sum(len(r['charges']) for r in records),
              tokens=sum(f['tokens'] for r in records for f in r['charges']),new_remote_calls=0,new_cost_cny=0,
              predictions_sha256=sha(OUT/'PREDICTIONS.json'),protocol_sha256=sha(OUT/'PROTOCOL.json')))
    else:
        save(OUT/'PREDICTIONS.json',records)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PROTOCOL.json','PREDICTIONS.json')})


def grade():
    rows,identity=verify();rec=load(OUT/'PREDICTIONS.json');audit=load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,v in zip(rec,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==v['case'];r['arms']['frozen76']=dict(decision=v['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,rec,(*run.ARMS,'frozen76'),'frozen_same','frozen76')
    known={identity[r['case']] for r in rows if r['phase']=='calibration'}
    old=load(parent.OUT/'PREDICTIONS.json')
    changes={}
    for k in run.ARMS:
        changes[k]=[r['case'] for r,v in zip(rec,old,strict=True) if r['arms'][k]['decision']!=v['arms'][k]['decision']]
    bins={'all':list(data.values()),'calibration':[],'evaluation':[],'with_calibration_task':[],'without_calibration_task':[]}
    family_cases=defaultdict(list)
    for r in data.values():
        k=identity[r['case']];r['family']=k;family_cases[k].append(r);bins[r['phase']].append(r)
        if r['phase']=='evaluation':
            bins['with_calibration_task' if k in known else 'without_calibration_task'].append(r)
    weighted={k:parent.family_summary(v) for k,v in bins.items()}
    pairs={}
    for arm in ('reference82','reference83','frozen_same','chronological_same'):
        cross=Counter()
        for members in family_cases.values():
            if len(members)==2:
                by={r['group']:r['arms'][arm]['joint'] for r in members}
                cross[('auto' if by['Algorithm-Generated'] else '-')+'/'+('hand' if by['Hand-Crafted'] else '-')]+=1
        pairs[arm]=dict(cross)
    cover={}
    for name in ('same','matched_other','frozen_analogy'):
        hits=set();first=set()
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            for i in range(3):
                picks={r['case']:v[i]['decision'] if i<len(v) else None for r in rec for v in [r['proposals'][name]['choices']]}
                parsed=official.exported(scorer,Path(tmp),str(i),rows,picks)
                match={c for c,v in parsed.items() if (v.get('predicted_agent'),v.get('predicted_step'))==tuple(gold[c])}
                if i==0:
                    first=match
                hits.update(match)
        cover[name]=dict(offered=sum(bool(r['proposals'][name]['choices']) for r in rec),first=len(first),top3=len(hits),
            base_misses_hit=[r['case'] for r in rec if r['case'] in hits and not data[r['case']]['arms']['reference83']['joint']])
    save(OUT/'FAMILY_SCORES.json',dict(by_split=weighted,within_task_pairs=pairs,changes_vs_verbatim=changes,coverage=cover,
        predictions_sha256=audit['predictions_sha256']))
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),family_score_sha256=sha(OUT/'FAMILY_SCORES.json'),
        audit_sha256=sha(OUT/'AUDIT.json'),predictions_sha256=audit['predictions_sha256'],official_scorer_sha256=pin))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        infer(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
