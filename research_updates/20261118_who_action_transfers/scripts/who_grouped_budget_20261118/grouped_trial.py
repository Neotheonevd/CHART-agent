"""Re-run the budgeted planner on three whole-question partitions and the original assignment."""
import argparse
from collections import Counter,defaultdict
from contextlib import closing,nullcontext
from pathlib import Path
import sqlite3
import sys
import tempfile
import splits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_task_family_20261118'))
import family_trial as parent

a,s=parent.a,parent.s
load,save,sha=s.load,s.save,s.sha
OUT=s.ROOT/'runs/who_grouped_budget184_20261118_01'
NATIVE=('online','frozen48','fixed_priority','in_order','without_proof_pruning')
ARMS=(*NATIVE,'terminal_rejection')


def code():
    return {f.relative_to(s.ROOT).as_posix():sha(f) for f in [*HERE.glob('*.py'),Path(a.__file__),
            Path(a.policy.__file__),Path(a.budget.__file__),Path(parent.old.policy.__file__)]}


def prepare():
    rows=parent.verify()
    groups=parent.family_rows(rows)
    data={k:splits.grouped(groups,k) for k in splits.DESIGNS}
    OUT.mkdir(exist_ok=False)
    save(OUT/'PARTITIONS.json',data)
    save(OUT/'PROTOCOL.json',dict(code=code(),n=len(rows),groups=sha(parent.OUT/'FAMILIES.json'),partitions_sha256=sha(OUT/'PARTITIONS.json'),
        design='Primary closest partition minimizes the total number of cases moved relative to original 48/136 while keeping both team calibration totals exactly 24. Never split a byte-identical question and reference. Use a deterministic SHA-256 tie-break. Two other label-free assignments use independently salted whole-family priorities; their 184-case sets overlap, so no significance is inferred across splits.',
        model='Rerun the current native online evidence-value and price allocator from zero, then freeze it after calibration, remove its value/price learning, use original row order, and remove proof-based pruning separately. Original input order within phases stays fixed. On the online arm also compute the terminal-rejection candidate with native quote registration. No training on attribution labels anywhere.',
        budgets=parent.old.parent.prev.base_caps(),budget_scope='Use the original absolute per-phase call and token limits on every partition, including all initial diagnoses, as well as the native three-post-request and 200000-post-token limit per case. Every case remains in the denominator. Family grouping can change strategy, task mix and expenditure; compare ablations within a partition.',
        output='All 184 official coordinates per arm/partition, calibration and evaluation marginals and joint, equal-question-weighted accuracy, allocated calls/tokens, and cross-partition per-case flips. The known design example of the 83 policy is reported separately. Developmental stress test using genuine cached model responses, no fresh independent episodes.'))
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['partitions_sha256']==sha(OUT/'PARTITIONS.json')
    assert p['groups']==sha(parent.OUT/'FAMILIES.json') and sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    rows=parent.verify()
    assert {k:splits.grouped(parent.family_rows(rows),k) for k in splits.DESIGNS}==load(OUT/'PARTITIONS.json')
    return rows


def terminal(row,public,base,db):
    solver=parent.old.policy
    cards=a.b.registry(public)
    graph=solver.build(public)
    choice=solver.decide(graph,cards,base['decision'],'terminal_rejection')
    pick=choice['decision']
    if pick==base['decision']:
        return pick
    seed=parent.old.entry.admitted_seed(db,row,public,base['charges'][0])
    if not seed:
        return base['decision']
    proofs=[v['value'] for k in choice['used'] for v in graph[k]['assertions'] if v['action']['step']==pick['step']]
    ref=min(proofs,key=lambda v:(v['start'],v['end']))
    b,h,_,_=a.e.native.bootstrap(row['case'],public,seed)
    win,status,receipt=a.b.nom.commit(b,h,pick,dict(start=ref['start'],end=ref['end'],kind='rejected_source_value'),
        'The original speaker asserted this value before a later speaker explicitly rejected it.')
    if status!='committed':
        return base['decision']
    assert win==pick and receipt['sha256']==ref['sha256']
    return win


def run(audit):
    rows=verify();assign=load(OUT/'PARTITIONS.json')
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    old=load(parent.old.parent.PARENT/'PREDICTIONS.json')
    pubs={r['case']:s.public_case(r) for r in rows}
    caps=parent.old.parent.prev.base_caps()
    binding=sha(OUT/'PROTOCOL.json')
    records={};schedules={}
    wire=a.parent.parent.wire_audit
    with s.offline(),tempfile.TemporaryDirectory(dir=HERE) as temp:
        sources=a.parent.parent.ProposalSources()
        backend=wire.PhysicalBytes(sources) if audit else sources
        with (wire.file_boundary() if audit else nullcontext()):
            for design,assignment in assign.items():
                revised=[dict(r,phase=assignment[r['case']]) for r in rows]
                items=[dict(case=r['case'],phase=r['phase'],group=r['group'],receipts={},arms={}) for r in revised]
                schedules[design]={}
                for arm in NATIVE:
                    folder=Path(temp)/design/arm
                    values,phases=a.execute(arm,revised,pubs,lambda _:backend,folder,caps,work_identity=binding)
                    schedules[design][arm]={k:{f:v[f] for f in ('caps','seeds','base','final','unstarted','opening_order','start_state','end_state')}
                                              for k,v in phases.items()}
                    for it,r,prior in zip(items,revised,old,strict=True):
                        case=r['case'];value=values[case]
                        cell=parent.old.parent.prev.capture(value,it['receipts'])
                        it['arms'][arm]=dict(decision=cell['decision'],requests=cell['requests'],denied=cell['denied'])
                        if design=='original':
                            assert case==prior['case'] and prior['arms'][arm]==cell
                            assert all(prior['receipts'][k]==it['receipts'][k] for k in cell['requests'])
                    if arm=='online':
                        for phase in phases:
                            uri=(folder/(phase+'.sqlite')).resolve().as_uri()+'?mode=ro'
                            with closing(sqlite3.connect(uri,uri=True)) as db:
                                for it,r in zip(items,revised,strict=True):
                                    if r['phase']==phase:
                                        base=values[r['case']]
                                        pick=terminal(r,pubs[r['case']],base,db)
                                        it['base']=base['decision']
                                        it['arms']['terminal_rejection']=dict(decision=pick,requests=it['arms'][arm]['requests'])
                records[design]=items
                print(('audited' if audit else 'ran'),design,flush=True)
    if audit:
        assert records==load(OUT/'PREDICTIONS.json') and schedules==load(OUT/'SCHEDULES.json')
        for design,arms in schedules.items():
            for arm,phases in arms.items():
                for phase,v in phases.items():
                    assert v['final']['calls']<=caps[phase]['calls'] and v['final']['tokens']<=caps[phase]['tokens']
                    fees=[r['receipts'][k] for r in records[design] if r['phase']==phase for k in r['arms'][arm]['requests']]
                    assert len(fees)==v['final']['calls'] and sum(f['tokens'] for f in fees)==v['final']['tokens']
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(rows),original_schedules_checked=len(NATIVE),
            native_partition_arms=len(assign)*len(NATIVE),official_examples_per_arm=len(rows),new_remote_calls=0,new_cost_cny=0,
            predictions_sha256=sha(OUT/'PREDICTIONS.json'),protocol_sha256=sha(OUT/'PROTOCOL.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'SCHEDULES.json',schedules)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PROTOCOL.json','PARTITIONS.json','PREDICTIONS.json','SCHEDULES.json')})


def grade():
    rows=verify();pred=load(OUT/'PREDICTIONS.json');assign=load(OUT/'PARTITIONS.json');aud=load(OUT/'AUDIT.json')
    assert aud['passed'] and aud['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    families={r['case']:r['family'] for r in load(parent.OUT/'FAMILIES.json')}
    frozen=load(s.predecessor.OUT/'PREDICTIONS.json')
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    splits_out={};per_case={};ref=None
    for design,items in pred.items():
        revised=[dict(r,phase=assign[design][r['case']]) for r in rows]
        for r,old in zip(items,frozen,strict=True):
            r['arms']['frozen76']=dict(decision=old['arms']['frozen76']['decision'])
        dest=OUT/('official_'+design);dest.mkdir(exist_ok=True)
        data,_,_,pin,summary=official.benchmark(dest,revised,items,(*ARMS,'frozen76'),'online','frozen76')
        if design=='original':
            ref=data
        per_case[design]=data
        for k,v in summary.items():
            subset=[r for r in data.values() if k in ('all',r['phase'],r['group'])]
            grouped=defaultdict(list)
            for r in subset:
                grouped[families[r['case']]].append(r)
            v['distinct_questions']=len(grouped)
            v['family_macro']={arm:sum(sum(r['arms'][arm]['joint'] for r in grp)/len(grp) for grp in grouped.values())/len(grouped) for arm in ARMS}
            v['excluding_design_case']={arm:dict(n=sum(r['case']!='Algorithm-Generated-29' for r in subset),
                joint=sum(r['arms'][arm]['joint'] for r in subset if r['case']!='Algorithm-Generated-29')) for arm in ('online','terminal_rejection')}
        splitmeta=dict(moved=sum(assign[design][r['case']]!=r['phase'] for r in rows))
        cal={families[r['case']] for r in revised if r['phase']=='calibration'}
        ev={families[r['case']] for r in revised if r['phase']=='evaluation'}
        splitmeta.update(overlap=len(cal&ev),calibration_questions=len(cal),evaluation_questions=len(ev))
        splits_out[design]=dict(summary=summary,partition=splitmeta)
    for design,values in per_case.items():
        splits_out[design]['paired_to_original_online']=dict(wins=[k for k in values if values[k]['arms']['online']['joint'] and not ref[k]['arms']['online']['joint']],
            losses=[k for k in values if ref[k]['arms']['online']['joint'] and not values[k]['arms']['online']['joint']])
    save(OUT/'SCORES.json',dict(passed=True,partitions=splits_out,per_case=per_case,official_scorer_sha256=pin,
        predictions_sha256=aud['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:{a:v['summary']['all']['arms'][a]['joint'] for a in ARMS} for k,v in splits_out.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
