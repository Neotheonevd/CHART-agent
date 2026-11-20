"""Evaluate a held-back budget for independent local challenges and preserve each actual fee."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

import challenge as c
import correction_trial as prior_trial

a,s,prev=c.a,c.s,c.prev
load,save,sha=s.load,s.save,s.sha
OUT=s.ROOT/'runs/who_blind_challenge184_20261118_01'


def code():
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in [*c.HERE.glob('*.py'),Path(c.rule.__file__)]}


def prepare():
    rows=prior_trial.verify()
    assert len(rows)==184 and load(prior_trial.OUT/'DONE.json')['score_sha256']==sha(prior_trial.OUT/'SCORES.json')
    protocol=dict(n=len(rows),code=code(),conditions=list(c.CONDITIONS),matched_controls=c.CONTROLS,
        reference=sha(prev.OUT/'PREDICTIONS.json'),relative_protocol=sha(prior_trial.OUT/'PROTOCOL.json'),
        relative_coverage=sha(prior_trial.OUT/'COVERAGE.json'),caps=prev.base_caps(),
        primary='learned20 on the 184 public traces vs reference82. Reserve 20% of post-seed phase call slots and token allowance for an independent, generic full-dialogue diagnosis. Recompute native choices under the smaller operational allowance; all denied attempts keep registered fallback. Include every task, all training and both role/window costs.',
        inference='Run original seeds first. Spend the reduced native allowance, then compare at most three retrospective source/feedback pairs with an independent true same-model global vote. Require its step and speaker to agree with the original event and its explanation to contain a bound verbatim witness. Abstain if the vote lies outside both roles. A whole-trace voter is not given the retrospective candidates. It only affects outputs after its own request has been funded.',
        allocation='Exclude cases without a distinct competing step. Sort by witnessed challenge score divided by the smallest quoted reserve, then public order, with already paid matching views first. Respect the local 3-post-call and 200000 post-token checks and absolute phase caps at dispatch. Admit at most one additional blind diagnosis per dispute. When continuing a closed ledger, replay the same logical prefix and charges without dispatching twice.',
        learning='On the completed views only, learn the rate of an action-supported challenge to the incumbent and the observed tokens per quoted reserve. Stratify by corrective statement, unresolved objection or typed plan stall. Initially sample each presentation twice when available; ties use indexed first. Compare frozen after 48, fixed indexed, fixed original. No attribution labels or unadmitted answer bytes enter learning.',
        variants='Reserve 10% for indexed, accept only leftover capacity after the full 82 parent, or start from the proof-pruned non-reopened economical 80. supplement82 preserves the complete 82 native route but allows at most one extra call per case on average and twice the former cohort token ceiling; per-case bounds stay in force. Report supplemental resources separately. Five matched controls use each primary paid response but limit which party and evidence can change the decision.',
        exposure='The earlier graph covered five previously missed coordinates and left final joint unchanged. Its aggregate gain/loss results and selected case identifiers in diagnostic output have been seen on this development set; no identity, outcome, score, or handpicked exception enters the policy. The independent voter and two view contracts predate this experiment.',
        audit='All predictions, returned-byte hashes, funding chronology, paired candidates and memories sealed before opening official labels. Rebuild every route from a second index of raw returns inside a file boundary. Verify the original 82 decision and full fee prefix independently on every case and check completed restart. A missing genuine return stops the study. No new physical API usage.')
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/'PROTOCOL.json',protocol);save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256'] and p['code']==code()
    assert p['relative_protocol']==sha(prior_trial.OUT/'PROTOCOL.json') and p['relative_coverage']==sha(prior_trial.OUT/'COVERAGE.json')
    assert p['reference']==sha(prev.OUT/'PREDICTIONS.json') and p['caps']==prev.base_caps()
    return prior_trial.verify()


def run(audit):
    rows=verify();binding=sha(OUT/'PROTOCOL.json');caps=prev.base_caps()
    pubs={r['case']:s.public_case(r) for r in rows}
    reference=load(prev.OUT/'PREDICTIONS.json')
    if audit:
        assert all(sha(OUT/n)==v for n,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
        held=load(OUT/'PREDICTIONS.json');sealed=load(OUT/'DISPATCH.json')
    records=[dict(case=r['case'],group=r['group'],phase=r['phase'],base=None,pairs=None,receipts={},arms={}) for r in rows]
    logs={};resources={};c.patient.cache_clear();wire=a.parent.parent.wire_audit
    with s.offline():
        source=a.parent.parent.ProposalSources()
        backend=wire.PhysicalBytes(source) if audit else source
        for cond in c.CONDITIONS:
            with tempfile.TemporaryDirectory(dir=c.HERE) as scratch:
                with (wire.file_boundary() if audit else nullcontext()):
                    outputs,logs[cond]=c.execute(cond,rows,pubs,lambda _:backend,Path(scratch),caps,binding)
                    if audit and cond=='learned20':
                        def forbid(*args):
                            raise AssertionError('Restored ledger requested an uncharged return')
                        again,ordered=c.execute(cond,rows,pubs,lambda _:forbid,Path(scratch),caps,binding)
                        assert again==outputs and ordered==logs[cond]
            if audit:
                assert logs[cond]==sealed[cond]
            for rec,ref in zip(records,reference,strict=True):
                cid=rec['case'];v=outputs[cid];assert ref['case']==cid
                if rec['pairs'] is None:
                    rec['pairs']=v['pairs']
                assert rec['pairs']==v['pairs']
                fees=v['charges'];refs=[]
                for fee in fees:
                    key=fee['request'];refs.append(key)
                    assert rec['receipts'].setdefault(key,fee)==fee
                vote=v['vote']
                if vote:
                    assert vote['fee'] in fees
                    if vote['action']:
                        z=vote['action'];assert z==c.prior.policy.locator(pubs[cid]['history'],z['step'],z['start'],z['end'])
                rec['arms'][cond]=dict(decision=v['decision'],incumbent=v['incumbent'],vote=vote,requests=refs,reason=v['reason'])
                if cond=='learned20':
                    for name,mode in c.CONTROLS.items():
                        rec['arms'][name]=dict(decision=v['modes'][mode],fee_arm=cond)
                if cond in ('available82','supplement82'):
                    old=ref['arms']['online'];prefix=refs[:len(old['requests'])]
                    assert v['incumbent']==old['decision'] and prefix==old['requests']
                    assert all(rec['receipts'][k]==ref['receipts'][k] for k in prefix)
                    rec['base']=v['incumbent'];rec['arms']['reference82']=dict(decision=v['incumbent'],requests=prefix)
            parts=list(logs[cond].values());events=[v for p in parts for v in p['trace']]
            resources[cond]=dict(calls=sum(p['final']['calls'] for p in parts),tokens=sum(p['final']['tokens'] for p in parts),
                independent_reads=len(events),newly_admitted=sum(v['disposition']=='new' for v in events),
                independent_tokens=sum(v['reported_tokens'] for v in events if v['disposition']=='new'))
            print(('Audited' if audit else 'Ran'),cond,flush=True)
    if audit:
        assert records==held
        save(OUT/'AUDIT.json',dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),resources=resources,
            matched_wire_controls=list(c.CONTROLS),closed_restart_submissions=0,physical_new_calls=0,new_cost_cny=0,
            historical_billed_cny=None,protocol_sha256=binding,predictions_sha256=sha(OUT/'PREDICTIONS.json'),dispatch_sha256=sha(OUT/'DISPATCH.json')))
    else:
        save(OUT/'PREDICTIONS.json',records);save(OUT/'DISPATCH.json',logs)
        save(OUT/'PREDICTIONS_FROZEN.json',{n:sha(OUT/n) for n in ('PREDICTIONS.json','DISPATCH.json','PROTOCOL.json')})


def grade():
    rows=verify();records=load(OUT/'PREDICTIONS.json');audit=load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,ref in zip(records,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==ref['case'];r['arms']['frozen76']=dict(decision=ref['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    names=(*c.CONDITIONS,*c.CONTROLS,'reference82','frozen76')
    data,gold,parser,scorer,summary=official.benchmark(OUT,rows,records,names,'learned20','frozen76')
    for g,v in summary.items():
        group=[r for r in data.values() if g in ('all',r['group'],r['phase'])]
        v['vs82']={n:official.pairs(group,n,'reference82') for n in names}
        v['vs_matched_native']=official.pairs(group,'learned20','learned20_retain')
    opportunities={}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for name in c.CONDITIONS:
            inc={r['case']:r['arms'][name]['incumbent'] for r in records}
            vote={r['case']:(r['arms'][name]['vote'] or {}).get('coord') for r in records}
            parsed={k:official.exported(parser,Path(tmp),k,rows,coords) for k,coords in [('incumbent',inc),('blind',vote)]}
            stats=dict(native_joint=0,funded=0,valid=0,grounded=0,correct_vote=0,could_fix=[],admitted_fix=[],wrong_switch=[],outside_local_pair=[],unwitnessed=[])
            for r in records:
                cid=r['case'];v=r['arms'][name];choice=v['vote']
                def joint(row):
                    return (row.get('predicted_agent'),row.get('predicted_step'))==gold[cid]
                good=joint(parsed['incumbent'][cid]);other=joint(parsed['blind'][cid]);final=data[cid]['arms'][name]['joint']
                stats['native_joint']+=good;stats['funded']+=bool(choice);stats['valid']+=bool(vote[cid]);stats['grounded']+=bool(choice and choice['action'])
                stats['correct_vote']+=other
                if not good and other:
                    stats['could_fix'].append(cid)
                    eligible={p[k] for p in r['pairs'] for k in ('origin','reporter')}
                    if final:stats['admitted_fix'].append(cid)
                    if vote[cid]['step'] not in eligible:stats['outside_local_pair'].append(cid)
                    if not choice['action']:stats['unwitnessed'].append(cid)
                if good and not final:stats['wrong_switch'].append(cid)
            opportunities[name]=stats
    save(OUT/'OPPORTUNITIES.json',dict(after_grading=True,conditions=opportunities))
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
        predictions_sha256=audit['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json'),opportunities_sha256=sha(OUT/'OPPORTUNITIES.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({n:v['joint'] for n,v in summary['all']['arms'].items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
