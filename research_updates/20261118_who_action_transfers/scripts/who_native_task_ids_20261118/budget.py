"""Rebuild balanced budgeted CoREx deployments with the upstream question_ID as the grouping unit."""
import argparse
from collections import defaultdict
from contextlib import closing,nullcontext
from pathlib import Path
import sqlite3
import sys
import tempfile

import metadata as ids
sys.path.insert(0,str(ids.HERE.parent/'who_grouped_budget_20261118'))
import grouped_trial as original

a,s=ids.a,ids.s
load,save,sha=ids.load,ids.save,ids.sha
OUT=s.ROOT/'runs/who_native_group_budget184_20261118_01'
DESIGNS=('closest','hash_a','hash_b')


def code():
    files=[Path(__file__).resolve(),Path(ids.__file__),Path(original.__file__),Path(original.splits.__file__),Path(a.__file__)]
    return {f.relative_to(s.ROOT).as_posix():sha(f) for f in files}


def prepare():
    _,groups=ids.verify()
    parts={k:original.splits.grouped(groups,k) for k in DESIGNS}
    OUT.mkdir(exist_ok=False);save(OUT/'PARTITIONS.json',parts)
    save(OUT/'PROTOCOL.json',dict(code=code(),native_families=sha(ids.OUT/'FAMILIES.json'),partitions_sha256=sha(OUT/'PARTITIONS.json'),
        comparison=sha(original.OUT/'SCORES.json'),caps=ids.family.old.parent.prev.base_caps(),n=184,
        design='Correct the previously text-grouped experiment using the exact upstream task identifier. Use the identical minimum-membership-change and two hash-based partition algorithms with the same salts, 24 calibration cases per team, and unchanged per-phase call/token ceilings; all 184 cases stay in every test. Validate that no official ID crosses any boundary. There are three additional ID pairs with wording differences.',
        outcomes='Run all five native allocator interventions from independent clean states in each new partition and re-register the terminal-rejection rule. The original split is exactly the already reconstructed default reference. Score official actor, step, joint, held-out portion, equally weighted upstream tasks, and paired changes. Sealed before scoring the corrected partitions. Attribution labels are never provided to the allocator.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    rows,meta=ids.verify()
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['native_families']==sha(ids.OUT/'FAMILIES.json') and p['comparison']==sha(original.OUT/'SCORES.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256'] and p['partitions_sha256']==sha(OUT/'PARTITIONS.json')
    assert load(OUT/'PARTITIONS.json')=={k:original.splits.grouped(meta,k) for k in DESIGNS}
    return rows,meta


def run(audit):
    rows,meta=verify();parts=load(OUT/'PARTITIONS.json');pubs={r['case']:s.public_case(r) for r in rows}
    if audit:
        assert all(sha(OUT/k)==h for k,h in load(OUT/'PREDICTIONS_FROZEN.json').items())
    records={};schedules={}
    caps=ids.family.old.parent.prev.base_caps();binding=sha(OUT/'PROTOCOL.json');wire=a.parent.parent.wire_audit
    original_records=load(original.OUT/'PREDICTIONS.json')['original']
    with s.offline(),tempfile.TemporaryDirectory(dir=ids.HERE) as tmp:
        bank=a.parent.parent.ProposalSources();backend=wire.PhysicalBytes(bank) if audit else bank
        with (wire.file_boundary() if audit else nullcontext()):
            for design,part in {'original':{r['case']:r['phase'] for r in rows},**parts}.items():
                revised=[dict(r,phase=part[r['case']]) for r in rows]
                items=[dict(case=r['case'],group=r['group'],phase=r['phase'],receipts={},arms={}) for r in revised]
                schedules[design]={}
                for arm in (('online',) if design=='original' else original.NATIVE):
                    folder=Path(tmp)/design/arm
                    outputs,phases=a.execute(arm,revised,pubs,lambda _:backend,folder,caps,work_identity=binding)
                    schedules[design][arm]={k:{f:v[f] for f in ('caps','seeds','base','final','unstarted','opening_order','start_state','end_state')} for k,v in phases.items()}
                    for it,r,old in zip(items,revised,original_records,strict=True):
                        case=r['case'];value=outputs[case]
                        cell=ids.family.old.parent.prev.capture(value,it['receipts'])
                        it['arms'][arm]=dict(decision=cell['decision'],requests=cell['requests'])
                        if design=='original':
                            assert case==old['case'] and it['arms'][arm]['decision']==old['arms'][arm]['decision'] and cell['requests']==old['arms'][arm]['requests']
                            assert all(it['receipts'][k]==old['receipts'][k] for k in cell['requests'])
                    if arm=='online':
                        for phase,v in phases.items():
                            uri=(folder/(phase+'.sqlite')).resolve().as_uri()+'?mode=ro'
                            with closing(sqlite3.connect(uri,uri=True)) as db:
                                for it,r in zip(items,revised,strict=True):
                                    if r['phase']==phase:
                                        case=r['case'];it['base']=outputs[case]['decision']
                                        pick=original.terminal(r,pubs[case],outputs[case],db)
                                        it['arms']['terminal_rejection']=dict(decision=pick,requests=it['arms'][arm]['requests'])
                    for phase,v in phases.items():
                        fees=[it['receipts'][k] for it in items if it['phase']==phase for k in it['arms'][arm]['requests']]
                        assert len(fees)==v['final']['calls']<=caps[phase]['calls']
                        assert sum(f['tokens'] for f in fees)==v['final']['tokens']<=caps[phase]['tokens']
                records[design]=items
                print(('audited' if audit else 'ran'),design,flush=True)
    if audit:
        assert records==load(OUT/'PREDICTIONS.json') and schedules==load(OUT/'SCHEDULES.json')
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(rows),checked_native_schedules=16,
            new_remote_calls=0,new_cost_cny=0,predictions_sha256=sha(OUT/'PREDICTIONS.json'),protocol_sha256=sha(OUT/'PROTOCOL.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'SCHEDULES.json',schedules)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PROTOCOL.json','PARTITIONS.json','PREDICTIONS.json','SCHEDULES.json')})


def grade():
    rows,meta=verify();rec=load(OUT/'PREDICTIONS.json');audit=load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    fam={r['case']:r['family'] for r in meta};prev=load(s.predecessor.OUT/'PREDICTIONS.json')
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    results={};case_tables={}
    for design,items in rec.items():
        arms=tuple(items[0]['arms'])
        for it,v in zip(items,prev,strict=True):
            assert it['case']==v['case'];it['arms']['frozen76']=dict(decision=v['arms']['frozen76']['decision'])
        revised=[dict(r,phase=it['phase']) for r,it in zip(rows,items,strict=True)]
        folder=OUT/('official_'+design);folder.mkdir(exist_ok=True)
        data,_,_,pin,summary=official.benchmark(folder,revised,items,(*arms,'frozen76'),'online','frozen76')
        cal={fam[r['case']] for r in revised if r['phase']=='calibration'}
        ev={fam[r['case']] for r in revised if r['phase']=='evaluation'}
        if design!='original':
            assert not cal & ev
        for name,v in summary.items():
            subset=[r for r in data.values() if name in ('all',r['phase'],r['group'])]
            groups=defaultdict(list)
            for r in subset:
                groups[fam[r['case']]].append(r)
            v['distinct_questions']=len(groups)
            v['question_macro']={arm:sum(sum(r['arms'][arm]['joint'] for r in g)/len(g) for g in groups.values())/len(groups) for arm in arms}
        results[design]=dict(summary=summary,overlap=len(cal&ev),calibration_questions=len(cal),evaluation_questions=len(ev),
            moved=sum(r['phase']!=it['phase'] for r,it in zip(rows,items,strict=True)))
        case_tables[design]=data
    save(OUT/'SCORES.json',dict(passed=True,partitions=results,per_case=case_tables,official_scorer_sha256=pin,
        predictions_sha256=audit['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:{a:v['summary']['all']['arms'][a]['joint'] for a in ('online','terminal_rejection')} for k,v in results.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
