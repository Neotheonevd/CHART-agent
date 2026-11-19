"""Evaluate all seven already-sealed downstream decisions on the new answer-hidden trials."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

MODES=('control','full','without_inherited_claim','without_outcome_connection','without_unchanged_page',
       'without_defended_incumbent','keep_every_forward_seed')


def load(path):
    return json.loads(path.read_bytes())


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def assemble(run,output):
    base=load(run/'COORDINATES.json')
    verify=load(run/'VERIFY.json')
    results={}
    for cell,code in verify['cell_exit_codes'].items():
        if code:
            continue
        folder=run/cell
        frozen=load(folder/'FROZEN.json')
        assert frozen['predictions_sha256']==hashfile(folder/'PREDICTIONS.json')
        assert frozen['reference_predictions']==verify['native'][cell]['decisions_sha256']
        assert frozen['schedule_sha256']==verify['native'][cell]['schedule_sha256']
        changes={arm:[] for arm in MODES}
        for before,r in zip(base[cell],load(folder/'PREDICTIONS.json'),strict=True):
            assert before['case']==r['case'] and before['charges']==r['charges']
            assert before['terminal']==r['arms']['control']['decision'] and before['final']==r['arms']['full']['decision']
            assert set(r['arms'])==set(MODES)
            for arm,res in r['arms'].items():
                if res['rule'] is None:
                    assert res['decision']==before['terminal'] and res['citation'] is None
                    continue
                citation=res['citation']
                assert set(citation)=={'agent','end','kind','sha256','start','step'}
                changes[arm].append(dict(case=r['case'],decision=res['decision'],rule=res['rule'],citation=citation))
        results[cell]=dict(frozen_prediction_sha256=frozen['predictions_sha256'],schedule_sha256=frozen['schedule_sha256'],
                           rules=changes)
    from execution import seal
    seal(output/'CASES.json',dict(cells=results,masked_protocol=hashfile(run/'PROTOCOL.json'),
        coordinates=hashfile(run/'COORDINATES.json'),receipt_ledger=hashfile(run/'RECEIPTS_HASHED.json'),
        missing={c:v for c,v in verify['cell_exit_codes'].items() if v}))


def calculate(kit,release,output):
    from grading import grade_decisions,paired
    from execution import seal
    rows=load(kit/'inputs/cohort.json')
    public=load(kit/'inputs/public.json')
    main=load(release/'SUMMARY.json')
    base=load(release/'COORDINATES.json')
    cases=load(output/'CASES.json')
    actual=load(release/'VERIFY.json')
    assert hashfile(release/'PROTOCOL.json')==cases['masked_protocol'] and hashfile(release/'COORDINATES.json')==cases['coordinates']
    assert hashfile(release/'RECEIPTS_HASHED.json')==cases['receipt_ledger']
    assert cases['missing']=={c:v for c,v in actual['cell_exit_codes'].items() if v}
    assert set(cases['cells'])=={c for c,v in actual['cell_exit_codes'].items() if not v}
    result={}
    with TemporaryDirectory() as tmp:
        for cell,blob in cases['cells'].items():
            assert blob['schedule_sha256']==actual['native'][cell]['schedule_sha256']
            assert set(blob['rules'])==set(MODES)
            native={r['case']:r for r in base[cell]}
            scores={}
            activation={}
            for arm in MODES:
                decisions={c:r['terminal'] for c,r in native.items()}
                seen=set()
                changes=blob['rules'][arm]
                for change in changes:
                    c=change['case']; proof=change['citation']; obs=public[c]['history'][proof['step']]
                    assert c not in seen and set(proof)=={'agent','end','kind','sha256','start','step'}
                    seen.add(c)
                    assert proof['agent']==(obs.get('name') or obs.get('role')) and 0<=proof['start']<proof['end']<=len(obs['content'])
                    quote=obs['content'][proof['start']:proof['end']]
                    assert sha256(quote.encode('utf8')).hexdigest()==proof['sha256']
                    assert {k:proof[k] for k in ('agent','step')}==change['decision']
                    decisions[c]=change['decision']
                if arm=='full':
                    assert all(decisions[c]==r['final'] for c,r in native.items())
                if arm=='control':
                    assert not changes
                dest=Path(tmp)/cell/arm
                dest.mkdir(parents=True)
                seal(dest/'predictions.json',[dict(case=c,decision=v) for c,v in decisions.items()])
                scores[arm]=grade_decisions(kit,dest,rows,decisions)
                activation[arm]=dict(triggers=len(changes),rules=dict(Counter(r['rule'] for r in changes)),
                                     changed=sum(decisions[r['case']]!=native[r['case']]['terminal'] for r in rows))
            assert scores['full']['groups']==main['cells'][cell]['groups']['final']
            assert scores['control']['groups']==main['cells'][cell]['groups']['terminal']
            result[cell]=dict(groups={a:s['groups'] for a,s in scores.items()},activation=activation,
                paired_full_minus={a:paired(rows,s,scores['full'])['official_text'] for a,s in scores.items()},
                paid_calls=0,reused_logical_calls=main['cells'][cell]['physical']['calls'],
                reused_tokens=main['cells'][cell]['physical']['usage']['total_tokens'])
    return dict(cells=result,missing=cases['missing'],new_calls=0,n_trajectories=184,
                interpretation='Retrospective transfer test of seven previously specified downstream decoders. Every complete new cell is included. Comparisons within a cell share all requests, replies and scheduling decisions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('build','verify'))
    parser.add_argument('--kit',required=True,type=Path)
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--downstream',required=True,type=Path)
    a=parser.parse_args()
    kit=a.kit.resolve();release=a.results.resolve();output=a.downstream.resolve()
    sys.path.insert(0,str(kit))
    from execution import seal
    if a.mode=='build':
        output.mkdir(parents=True,exist_ok=True)
        assemble(release,output)
    data=calculate(kit,release,output)
    if a.mode=='build':
        seal(output/'SCORES.json',data)
    else:
        assert data==load(output/'SCORES.json')
    print(len(data['cells']),'complete cells,',len(MODES),'downstream settings, zero new calls',flush=True)
