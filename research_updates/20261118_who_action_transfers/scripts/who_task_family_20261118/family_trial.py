"""Question-clustered diagnostics and a source-cited, chronological transfer on Who&When."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import lru_cache
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from unittest.mock import patch

import family_run as runner

a,s,old=runner.a,runner.s,runner.old
ROOT=s.ROOT
OUT=ROOT/'runs/who_task_family184_20261118_02'
load,save,sha=s.load,s.save,s.sha


def pins():
    files=[*runner.HERE.glob('*.py'),Path(runner.policy.__file__),Path(runner.deploy.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def family_rows(rows):
    return [dict(case=r['case'],group=r['group'],phase=r['phase'],family=runner.policy.family(s.public_case(r))) for r in rows]


def prepare():
    rows=old.verify()
    groups=family_rows(rows)
    OUT.mkdir(exist_ok=False)
    save(OUT/'FAMILIES.json',groups)
    protocol=dict(n=len(rows),code=pins(),family_sha256=sha(OUT/'FAMILIES.json'),parent=sha(old.OUT/'PREDICTIONS.json'),
        arms=list(runner.ARMS),primary='frozen_same versus reference83. Only a completed diagnosis for the same byte-identical public question and task reference in the 48 calibration cases can enter the frozen memory. Rebind to a current authored operation. The earlier diagnosis is a model output, never a gold attribution.',
        scheduling='Use the original 48/136 cohort allocation under both phase and per-case caps. Run all native 82/83 judgments and pay their normal receipts. Fold outputs in original in-phase order once the native judgments for that phase are available. Never expose a future case to a transfer decision. No extra model calls. The 184-case score is preserved. Extra donor material is explicitly reported as a memory-assisted experimental setting.',
        ablations='Also allow chronological donors, remove the current diagnostic corroboration, always follow the top source, allow task wording to serve as evidence, or swap the nominated donor step for the first other authored step. A different prior question from the other team format matched by question-word Jaccard is the placebo on the same exposures. Test analogy from frozen calibration on all evaluation cases and a registration based solely on the current diagnosis with/without an actor restriction.',
        evidence='Segment authored operations, bind original source and destination spans, mask any query or answer words, weight shared words by within-current-trace document frequency. A distinctive winner requires two uncommon terms or a typed/phrase anchor plus an uncommon term and a 1.20 score margin. Strict transfer also requires overlapping action types and independent retrieval of the identical target from the current seed explanation. Unresolved cases keep the native answer. Native registrar validates every alternative.',
        grading='Score both official groups and all 184 traces. Separately give 19 evaluation traces with a calibration twin and 117 without one, family-weighted Joint, outcomes on both team traces of the 42 exact pairs, and top-three candidate coverage. These historical cases have been used for previous design; no subgroup is an independent blind replication. The presence of repeated questions does not establish label leakage.',
        exposure='Only public group sizes and exact question/reference matching were inspected to design this comparison. The 83 baseline has a known design case. Current code, family accounting, and both source and recipient rules are sealed before scoring.')
    save(OUT/'PROTOCOL.json',protocol)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert p['code']==pins() and p['parent']==sha(old.OUT/'PREDICTIONS.json')
    rows=old.verify()
    assert p['family_sha256']==sha(OUT/'FAMILIES.json') and family_rows(rows)==load(OUT/'FAMILIES.json')
    return rows


def run(audit):
    rows=verify()
    if audit:
        assert all(sha(OUT/k)==v for k,v in load(OUT/'PREDICTIONS_FROZEN.json').items())
    publics={r['case']:s.public_case(r) for r in rows}
    caps=old.parent.prev.base_caps()
    binding=sha(old.parent.PARENT/'PROTOCOL.json')
    wire=a.parent.parent.wire_audit
    with s.offline(), tempfile.TemporaryDirectory(dir=runner.HERE) as scratch:
        root=Path(scratch)
        src=a.parent.parent.ProposalSources()
        if audit:
            http=wire.HTTPFixture(wire.PhysicalBytes(src))
            codec=a.e.http_library()
            @lru_cache(maxsize=None)
            def exchange(case):
                return a.e.durable.AuditedExchange(root/'journals'/case,codec,wire.TEST_ENV)
            env=patch.dict(os.environ,{wire.TEST_ENV:'offline-fixture-value'})
            transport=patch.object(urllib.request,'urlopen',http)
        else:
            exchange=lambda _:src
            env=transport=None
        with (wire.file_boundary() if audit else nullcontext()), (env or nullcontext()), (transport or nullcontext()):
            records=runner.execute(rows,publics,exchange,root,caps,binding)
            if audit:
                calls=sum(len(r['charges']) for r in records)
                assert len(http.sent)==calls==sum(exchange(r['case']).submitted for r in rows)
                def forbid(*args):
                    raise AssertionError('Completed research ledger opened another transport')
                assert runner.execute(rows,publics,lambda _:forbid,root,caps,binding)==records
    prior=load(old.OUT/'PREDICTIONS.json')
    for r,v in zip(records,prior,strict=True):
        assert r['case']==v['case'] and r['charges']==v['charges']
        assert r['arms']['reference82']['decision']==v['arms']['reference82']['decision']
        assert r['arms']['reference83']['decision']==v['arms']['terminal_rejection']['decision']
    if audit:
        assert load(OUT/'PREDICTIONS.json')==records
        save(OUT/'AUDIT.json',dict(passed=True,exact_parent_ledgers=len(records),two_reference_decisions_verified=2*len(records),
            calls=calls,verified_http_bodies=len(http.sent),tokens=sum(f['tokens'] for r in records for f in r['charges']),
            completed_restart_submissions=0,new_remote_calls=0,new_cost_cny=0,
            protocol_sha256=sha(OUT/'PROTOCOL.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    else:
        save(OUT/'PREDICTIONS.json',records)
        save(OUT/'PREDICTIONS_FROZEN.json',{k:sha(OUT/k) for k in ('PREDICTIONS.json','PROTOCOL.json','FAMILIES.json')})


def family_summary(members):
    answers=defaultdict(list)
    for r in members:
        answers[r['family']].append(r)
    out={}
    for arm in runner.ARMS:
        credits=[sum(r['arms'][arm]['joint'] for r in grp)/len(grp) for grp in answers.values()]
        out[arm]=dict(joint=sum(r['arms'][arm]['joint'] for r in members),
                      question_macro=sum(credits)/len(credits) if credits else None)
    return dict(n=len(members),questions=len(answers),arms=out)


def grade():
    rows=verify();records=load(OUT/'PREDICTIONS.json');aud=load(OUT/'AUDIT.json')
    assert aud['passed'] and aud['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    for r,v in zip(records,load(s.predecessor.OUT/'PREDICTIONS.json'),strict=True):
        assert r['case']==v['case']
        r['base']=r['arms']['reference83']['decision']
        r['arms']['frozen76']=dict(decision=v['arms']['frozen76']['decision'])
    sys.path.insert(0,str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    data,gold,scorer,pin,summary=official.benchmark(OUT,rows,records,(*runner.ARMS,'frozen76'),'frozen_same','frozen76')
    case_records={r['case']:r for r in records}
    for key,r in data.items():
        r['family']=case_records[key]['family']
        r['order']=case_records[key]['order']
    families=defaultdict(list)
    for r in data.values():
        families[r['family']].append(r)
    known={r['family'] for r in data.values() if r['phase']=='calibration'}
    eval_rows=[r for r in data.values() if r['phase']=='evaluation']
    bins={'all':list(data.values()),'calibration':[r for r in data.values() if r['phase']=='calibration'],
          'evaluation':eval_rows,'evaluation_with_calibration_twin':[r for r in eval_rows if r['family'] in known],
          'evaluation_without_calibration_twin':[r for r in eval_rows if r['family'] not in known],
          'first_occurrence':[min(v,key=lambda x:x['order']) for v in families.values()],
          'second_occurrence':[max(v,key=lambda x:x['order']) for v in families.values() if len(v)==2]}
    family_stats={k:family_summary(items) for k,items in bins.items()}
    joint_pairs={}
    for arm in runner.ARMS:
        cells=Counter()
        for v in families.values():
            if len(v)==2:
                by={r['group']:r['arms'][arm]['joint'] for r in v}
                cells[('auto' if by['Algorithm-Generated'] else '-')+'/'+('hand' if by['Hand-Crafted'] else '-')]+=1
        joint_pairs[arm]=dict(cells)
    for key,v in summary.items():
        items=[r for r in data.values() if key in ('all',r['group'],r['phase'])]
        v['vs83']={arm:official.pairs(items,arm,'reference83') for arm in runner.ARMS}
    coverage={}
    for name in records[0]['proposals']:
        hits=set();first=set();with_candidates=set()
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            for rank in range(3):
                options={}
                for r in records:
                    proposed=r['proposals'][name]['choices']
                    options[r['case']]=proposed[rank]['decision'] if len(proposed)>rank else None
                    if proposed:
                        with_candidates.add(r['case'])
                decoded=official.exported(scorer,Path(tmp),str(rank),rows,options)
                matched={k for k,v in decoded.items() if (v.get('predicted_agent'),v.get('predicted_step'))==tuple(gold[k])}
                hits.update(matched)
                if rank==0:
                    first=matched
        coverage[name]={k:dict(with_candidates=sum(v['case'] in with_candidates for v in values),
                rank1=sum(v['case'] in first for v in values),top3=sum(v['case'] in hits for v in values),
                reference83_misses_in_top3=[v['case'] for v in values if v['case'] in hits and not v['arms']['reference83']['joint']])
            for k,values in bins.items()}
    save(OUT/'FAMILY_SCORES.json',dict(by_split=family_stats,paired_questions=joint_pairs,question_multiplicities=dict(Counter(map(len,families.values()))),
        coverage=coverage,official_scorer_sha256=pin,predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    save(OUT/'SCORES.json',dict(passed=True,summary=summary,per_case=list(data.values()),official_scorer_sha256=pin,
        family_score_sha256=sha(OUT/'FAMILY_SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json')))
    save(OUT/'DONE.json',dict(passed=True,score_sha256=sha(OUT/'SCORES.json'),audit_sha256=sha(OUT/'AUDIT.json')))
    print({k:v['joint'] for k,v in summary['all']['arms'].items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','audit','score'))
    stage=cli.parse_args().stage
    if stage in ('predict','audit'):
        run(stage=='audit')
    else:
        {'prepare':prepare,'score':grade}[stage]()
