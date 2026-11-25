"""Compare an explicit final rejection of a typed value against its source and its reporter."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_retrospective_20261118'))
import correction_trial as parent
from selective_worktree_rules import who_rejected_claims as policy

entry,a,s=parent.entry,parent.a,parent.s
load,sha,save=s.load,s.sha,s.save
OUT=s.ROOT/'runs/who_rejected_claims184_20261118_01'


def code():
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in [*HERE.glob('*.py'),Path(policy.__file__)]}


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==code() and p['parent']==sha(parent.OUT/'PREDICTIONS.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    return parent.verify()


def prepare():
    rows=parent.verify();assert len(rows)==184
    doc=dict(n=len(rows),code=code(),parent=sha(parent.OUT/'PREDICTIONS.json'),arms=list(policy.MODES),
        primary='terminal_rejection vs exact reproduceable reference82 at the same realized 512 requests. A reviewer can itself be the last substantive event. Require a backward-looking explicit rejection of an earlier assertion, not a hypothetical problem. A typed value of the disputed clause must be identifiable in a preceding affirmative source statement. Competing original source steps cause abstention.',
        outcome='The objection is terminal, or its stated replacement is subsequently used in the final authored message. If the only repaired terminal value matches the complete public task reference, retain the incumbent. Normalize full unambiguous calendar dates, typed quantities and identifiers; retain verbatim offsets and canonical identity digests. The input excludes attribution labels. A rejection is dialogue evidence, not independently verified causality.',
        ablations='Require neither a downstream terminal witness nor a unique original assertion, allow any mention, drop the task-repair veto, select the reporter, or fall back to the preceding broader correction graph. All arms use the same metered parent decisions; no new model.',
        exposure='Designed after inspecting developmental cases and in particular the date objection in Algorithm-Generated-29. No case numbers, people, collection IDs, dates, domain terms or label-selected lists enter the method. Report any known-case improvement explicitly and separately count all other paired changes. Sealed full cohort before scoring. No new independent test evidence can be claimed.')
    OUT.mkdir(parents=True,exist_ok=False);save(OUT/'PROTOCOL.json',doc)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def one(public,incumbent,graph):
    a.e.native.reject_gold(public)
    cards=a.b.registry(public);items=policy.build(public);h=public['history']
    for x in items:
        refs=[x['challenge'],x['rejected_value']]+([x['terminal']] if x['terminal'] else [])
        for v in x['mentions']+x['assertions']:
            assert v['action']['step']<x['challenger']
            refs.extend([v['action'],v['value']])
            for z in (v['value'],x['rejected_value']):
                raw=h[z['step']]['content'][z['start']:z['end']]
                # Quoted atoms are cited inside their delimiters. The full sentence still proves their type.
                if x['value_kind']!='quoted':
                    assert any(policy.evidence.digest(k+'|'+val)==x['value_identity'] for k,val in policy.values(raw))
        for z in refs:
            assert z==policy.evidence.locator(h,z['step'],z['start'],z['end'])
    arms={m:policy.decide(items,cards,incumbent,m,graph) for m in policy.MODES}
    assert all(v['decision']==incumbent or a.b.policy.bound(v['decision'],cards) for v in arms.values())
    return arms,items


def run(audit):
    rows=verify();pubs={r['case']:s.public_case(r) for r in rows};wire=a.parent.parent.wire_audit
    if audit:assert all(sha(OUT/k)==v for k,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    ref=load(parent.OUT/'PREDICTIONS.json');caps=parent.prev.base_caps();binding=sha(parent.PARENT/'PROTOCOL.json')
    with s.offline(),tempfile.TemporaryDirectory(dir=HERE) as temp:
        source=a.parent.parent.ProposalSources();backend=wire.PhysicalBytes(source) if audit else source
        with (wire.file_boundary() if audit else nullcontext()):
            derived,_,_=entry.execute(rows,pubs,lambda _:backend,Path(temp),caps,binding)
            records=[]
            for r in derived:
                cid=r['case'];answers,items=one(pubs[cid],r['base'],r['arms']['grounded']['decision'])
                records.append(dict(case=cid,group=r['group'],phase=r['phase'],base=r['base'],arms=answers,evidence=items,charges=r['charges']))
    assert derived==ref
    if audit:
        assert records==load(OUT/'PREDICTIONS.json')
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(rows),eligible_records=sum(len(r['evidence']) for r in records),
            cases_with_evidence=sum(bool(r['evidence']) for r in records),cases_admitted=sum(bool(r['arms']['terminal_rejection']['used']) for r in records),
            calls=sum(len(r['charges']) for r in records),tokens=sum(f['tokens'] for r in records for f in r['charges']),
            new_remote_calls=0,new_cost_cny=0,protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'PREDICTIONS_FROZEN.json',{n:sha(OUT/n) for n in ('PREDICTIONS.json','PROTOCOL.json')})


def grade():
    rows=verify();rec=load(OUT/'PREDICTIONS.json');aud=load(OUT/'AUDIT.json')
    assert aud['passed'] and aud['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,ref in zip(rec,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==ref['case'];r['arms']['frozen76']=dict(decision=ref['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    data,_,_,scorer,summary=official.benchmark(OUT,rows,rec,(*policy.MODES,'frozen76'),'terminal_rejection','frozen76')
    for k,v in summary.items():
        group=[r for r in data.values() if k in ('all',r['group'],r['phase'])]
        v['vs82']={mode:official.pairs(group,mode,'reference82') for mode in policy.MODES}
    separated=official.pairs([r for r in data.values() if r['case']!='Algorithm-Generated-29'],'terminal_rejection','reference82')
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),excluding_design_example=separated,
        official_scorer_sha256=scorer,predictions_sha256=aud['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):run(stage=='audit')
    else:{'prepare':prepare,'score':grade}[stage]()
