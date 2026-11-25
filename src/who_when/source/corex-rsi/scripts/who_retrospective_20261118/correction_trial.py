"""Predeclare the correction retriever, reproduce the 82 baseline, then open the official scores."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

import retrospective as entry

prev,a,s,policy=entry.previous,entry.a,entry.s,entry.policy
sha,save,load=s.sha,s.save,s.load
OUT=s.ROOT/'runs/who_retrospective184_20261118_01'
PARENT=prev.OUT


def pins():
    files=[*entry.HERE.glob('*.py'),Path(policy.__file__)]
    return {p.relative_to(s.ROOT).as_posix():sha(p) for p in files}


def deps():
    return {k:sha(PARENT/k) for k in ('PROTOCOL.json','PREDICTIONS.json','ALLOCATION.json','AUDIT.json','DONE.json')}


def prepare():
    rows=prev.verify()
    assert len(rows)==184 and load(PARENT/'DONE.json')['audit_sha256']==sha(PARENT/'AUDIT.json')
    protocol=dict(n=len(rows),arms=list(policy.ARMS),code=pins(),inputs=deps(),caps=prev.base_caps(),
        primary='grounded vs sealed reference82 on all 184. Same case, request bytes, model, seed and actual charges. Report joint, actor and step; secondary official splits include 48 calibration and 136 evaluation.',
        graph='Read later participant corrections, explicit alternate values, or typed planner evidence of stalling. Link them to earlier authored source passages using within-trace rare tokens outside question, reference and speaker names. Cite exact UTF-8-decoded offsets in both ends. Trace the disputed material into the last authored outcome, suppress a candidate when a specific replacement is visibly used. Earliest/source and reporter/owner controls compete.',
        commit='Rank each proposed step once. The primary needs visible reuse into the outcome or an independently supported, explicit/attributed objection, or a witnessed named direct correction, plus a two-point advantage over another origin. Candidate set and top three saved even when the policy retains the initial attribution. A model diagnosis can provide corroboration only if it came from the same metered seed as the baseline.',
        controls='Remove initial-diagnosis support, terminal checking or the competitive abstention. Restrict to the incumbent speaker, choose earliest source, or blame the feedback speaker. All use the identical real parent ledger.',
        exposure='The 82 parent and earlier developmental errors were examined. This new implementation was specified from aggregate diagnosis, previous methods, synthetic fixtures and unscored examples from the 48-case calibration prefix. The inference never receives a filename, case ID, gold coordinate, source-specific correctness mark or other arm decision except its real deployed incumbent.',
        coverage='After every prediction is sealed, apply the official prediction parser to graph ranks 1–3. Within parent misses, test newly proposed correct coordinates against the earlier seven-arm proposal union, and separately count actual final conversions and regressions. No new proposal is credited as a final hit without a committed correct answer.',
        accounting='Archived deepseek-flash responses. All conditions have the 512/2631734 shared parent usage, subject to original 515/2725222 ceilings. CPU-only source analysis. No remote requests or conversion of historical tokens to currency.')
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/'PROTOCOL.json',protocol)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert p['code']==pins() and p['inputs']==deps() and p['caps']==prev.base_caps()
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    return prev.verify()


def run(audit):
    rows=verify()
    publics={r['case']:s.public_case(r) for r in rows}
    caps=prev.base_caps();binding=sha(PARENT/'PROTOCOL.json')
    if audit:
        assert all(sha(OUT/n)==v for n,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    wire=a.parent.parent.wire_audit
    with s.offline(),tempfile.TemporaryDirectory(dir=entry.HERE) as temp:
        src=a.parent.parent.ProposalSources()
        backend=wire.PhysicalBytes(src) if audit else src
        with (wire.file_boundary() if audit else nullcontext()):
            records,schedule,baseline=entry.execute(rows,publics,lambda _:backend,Path(temp),caps,binding)
        if audit:
            def never(*args):
                raise AssertionError('A restarted model-facing policy dispatched again')
            with wire.file_boundary():
                again,traces,old=entry.execute(rows,publics,lambda _:never,Path(temp),caps,binding)
                assert (again,traces,old)==(records,schedule,baseline)
    reference=load(PARENT/'PREDICTIONS.json')
    assert schedule==load(PARENT/'ALLOCATION.json')['online']
    for v,ref in zip(records,reference,strict=True):
        case=v['case'];ledger={}
        assert case==ref['case'] and v['base']==ref['arms']['online']['decision']
        assert prev.capture(baseline[case],ledger)==ref['arms']['online']
        assert all(ref['receipts'][k]==fee for k,fee in ledger.items())
    if audit:
        assert records==load(OUT/'PREDICTIONS.json')
        save(OUT/'AUDIT.json',dict(passed=True,n=len(rows),exact_parent_ledgers=len(reference),
            new_remote_calls=0,new_cost_cny=0,completed_restart_submissions=0,independently_rebuilt_graphs=len(rows),
            calls=sum(len(r['charges']) for r in records),tokens=sum(x['tokens'] for r in records for x in r['charges']),
            eligible_edges=sum(r['proof']['edge_count'] for r in records),cases_with_edges=sum(bool(r['proof']['edge_count']) for r in records),
            protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    else:
        save(OUT/'PREDICTIONS.json',records)
        save(OUT/'PREDICTIONS_FROZEN.json',{n:sha(OUT/n) for n in ('PROTOCOL.json','PREDICTIONS.json')})


def grade():
    rows=verify();records=load(OUT/'PREDICTIONS.json');aud=load(OUT/'AUDIT.json')
    assert aud['passed'] and aud['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    for r,old in zip(records,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==old['case']
        r['arms']['frozen76']=dict(decision=old['arms']['frozen76']['decision'])
    data,gold,parser,scorer,summary=official.benchmark(OUT,rows,records,(*policy.ARMS,'frozen76'),'grounded','frozen76')
    for group,summary_group in summary.items():
        group_rows=[r for r in data.values() if group in ('all',r['phase'],r['group'])]
        summary_group['vs82']={arm:official.pairs(group_rows,arm,'reference82') for arm in policy.ARMS}
    last=load(PARENT/'FAILURE_COVERAGE.json')
    earlier=last['per_case']
    assert last['scores_sha256'][PARENT.name]==sha(PARENT/'SCORES.json')
    assert set(earlier)=={cid for cid,v in data.items() if not v['arms']['reference82']['joint']}
    coverage={}
    with tempfile.TemporaryDirectory(dir=OUT) as t:
        for arm in ('grounded','same_actor','without_terminal_check'):
            correct={cid:None for cid in data}
            for rank in (0,1,2):
                choices={r['case']:(v[rank] if len(v)>rank else None) for r in records for v in [r['arms'][arm]['nominees']]}
                decoded=official.exported(parser,Path(t),str(rank),rows,choices)
                for cid,v in decoded.items():
                    if (v.get('predicted_agent'),v.get('predicted_step'))==gold[cid] and correct[cid] is None:
                        correct[cid]=rank+1
            available=[r['case'] for r in records if r['arms'][arm]['nominees']]
            missed=[cid for cid in earlier if correct[cid]]
            coverage[arm]=dict(cases_nominated=len(available),suggestions=sum(len(r['arms'][arm]['nominees']) for r in records),
                all_rank1=sum(v==1 for v in correct.values()),all_top3=sum(bool(v) for v in correct.values()),
                parent_errors_with_nominee=sum(c in earlier for c in available),parent_errors_correct_top3=missed,
                newly_covered=[c for c in missed if not earlier[c]['correct_proposed_in_earlier_pool']],
                earlier_covered=[c for c in missed if earlier[c]['correct_proposed_in_earlier_pool']],
                final_conversions=[c for c in earlier if data[c]['arms'][arm]['joint']],ranks=correct)
    save(OUT/'COVERAGE.json',dict(after_grading=True,prior_sha256=sha(PARENT/'FAILURE_COVERAGE.json'),arms=coverage))
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=scorer,
        predictions_sha256=aud['predictions_sha256'],audit_sha256=sha(OUT/'AUDIT.json'),coverage_sha256=sha(OUT/'COVERAGE.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({arm:x['joint'] for arm,x in summary['all']['arms'].items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
