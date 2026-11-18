"""Score a blinded-registration intervention on identical funded traces from four prespecified routes."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

import registration as entry

parent,c,a,s,policy=entry.parent,entry.c,entry.a,entry.s,entry.rule
load,sha,save=s.load,s.sha,s.save
OUT=s.ROOT/'runs/who_vote_registration184_20261118_01'


def code():
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in [*entry.HERE.glob('*.py'),Path(policy.__file__)]}


def prepare():
    rows=parent.verify()
    assert len(rows)==184 and load(parent.OUT/'DONE.json')['score_sha256']==sha(parent.OUT/'SCORES.json')
    doc=dict(n=len(rows),code=code(),routes=list(entry.ROUTES),variants=list(policy.MODES),
        parent_predictions=sha(parent.OUT/'PREDICTIONS.json'),parent_dispatch=sha(parent.OUT/'DISPATCH.json'),
        primary='original20_contrastive vs original20_blind_parent on exactly the preceding physically admitted route. Also report vs reference82. Select the unnumbered route from the exposed development experiment because 15 of 30 independently funded views failed registration; 8 had the named actor next to the claimed number.',
        rule='Keep the acquisition and its learning signal frozen. A mistyped coordinate can only move to an observed step of the named actor when exact action evidence and passage ranking agree, or when an unambiguous strong verbatim quote identifies it. Before overriding the incumbent, the claim must have individually distinguishing words against each local rival; exclude the actual task and reference vocabulary. Require an original action citation or agreement of both rebound signals. Do not assume a universal off-by-one convention.',
        controls='Suppress rebinding, remove required distinctions, permit only an adjacent reinterpretation, or permit a well-evidenced outside candidate. Include the untouched blind decision and native decision with the identical acquisition cost. Also use learned20, leftover-only reference82 and separately marked higher-cost supplement82 routes.',
        scope='All 184 publicly exposed trajectories. No live API. Checks operate on the initial native/incumbent plus the actual earned independent response. No attribution label, case identity or correctness flag in the registration function. Rebuild native and independent answer bytes and compare the full per-case request sequence for every route. Freeze all predictions before grading.')
    OUT.mkdir(parents=True,exist_ok=False);save(OUT/'PROTOCOL.json',doc)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256'] and p['code']==code()
    assert p['parent_predictions']==sha(parent.OUT/'PREDICTIONS.json') and p['parent_dispatch']==sha(parent.OUT/'DISPATCH.json')
    return parent.verify()


def run(audit):
    rows=verify();caps=c.prev.base_caps();parent_binding=sha(parent.OUT/'PROTOCOL.json')
    refs=load(parent.OUT/'PREDICTIONS.json');expected_schedule=load(parent.OUT/'DISPATCH.json')
    pubs={r['case']:s.public_case(r) for r in rows};forms={};resources={}
    records=[dict(case=r['case'],group=r['group'],phase=r['phase'],base=None,arms={},observed={},receipts={},paths={}) for r in rows]
    if audit:assert all(sha(OUT/n)==v for n,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    wire=a.parent.parent.wire_audit;c.patient.cache_clear()
    with s.offline():
        source=a.parent.parent.ProposalSources();backend=wire.PhysicalBytes(source) if audit else source
        for route in entry.ROUTES:
            forms[route]=Counter()
            with tempfile.TemporaryDirectory(dir=entry.HERE) as temp,(wire.file_boundary() if audit else nullcontext()):
                out,logs=entry.execute(route,rows,pubs,lambda _:backend,Path(temp),caps,parent_binding)
            assert logs==expected_schedule[route]
            for row,ref,rec in zip(rows,refs,records,strict=True):
                cid=rec['case'];v=out[cid];base=ref['arms'][route]
                assert cid==ref['case'] and v['blind']==base['vote'] and v['incumbent']==base['incumbent']
                fees=v['fees'];assert [f['request'] for f in fees]==base['requests'] and all(f==ref['receipts'][f['request']] for f in fees)
                assert v['actions']['blind_parent']==base['decision']
                rec['paths'][route]=base['requests'];rec['base']=ref['base']
                rec['arms']['reference82']=dict(decision=ref['base'])
                for f in fees:assert rec['receipts'].setdefault(f['request'],f)==f
                rec['observed'][route]=v['adjudication']
                for mode,ans in v['actions'].items():
                    assert ans==v['incumbent'] or a.b.policy.bound(ans,a.b.registry(pubs[cid]))
                    rec['arms'][route+'_'+mode]=dict(decision=ans)
                e=v['adjudication']
                if e:
                    forms[route][e['kind']]+=1
                    if e['distinguished']:forms[route]['distinguished']+=1
                    marks=[v for z in e['rival_contrasts'] or [] for v in z['source_terms']]+([e['source']] if e['source'] else [])
                    for z in marks:assert z==c.prior.policy.locator(pubs[cid]['history'],z['step'],z['start'],z['end'])
            resources[route]={k:sum(x['final'][k] for x in logs.values()) for k in ('calls','tokens')}
            print(('Audited' if audit else 'Ran'),route,flush=True)
    if audit:
        assert records==load(OUT/'PREDICTIONS.json')
        save(OUT/'AUDIT.json',dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),reconstructed_route_ledgers=len(rows)*len(entry.ROUTES),
            resources=resources,forms={k:dict(v) for k,v in forms.items()},new_remote_calls=0,new_cost_cny=0,
            protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'PREDICTIONS_FROZEN.json',{n:sha(OUT/n) for n in ('PREDICTIONS.json','PROTOCOL.json')})


def grade():
    rows=verify();rec=load(OUT/'PREDICTIONS.json');audit=load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,old in zip(rec,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==old['case'];r['arms']['frozen76']=dict(decision=old['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    arms=[*rec[0]['arms']];primary='original20_contrastive'
    data,_,_,scorer,summary=official.benchmark(OUT,rows,rec,arms,primary,'frozen76')
    for key,v in summary.items():
        group=[r for r in data.values() if key in ('all',r['group'],r['phase'])]
        v['vs82']={route:official.pairs(group,route+'_contrastive','reference82') for route in entry.ROUTES}
        v['vs_blind']={route:official.pairs(group,route+'_contrastive',route+'_blind_parent') for route in entry.ROUTES}
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
        audit_sha256=sha(OUT/'AUDIT.json'),predictions_sha256=audit['predictions_sha256']))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({route:summary['all']['arms'][route+'_contrastive']['joint'] for route in entry.ROUTES})


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):run(stage=='audit')
    else:{'prepare':prepare,'score':grade}[stage]()
