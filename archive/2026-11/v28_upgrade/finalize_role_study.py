"""Recover scoring after orchestration failure, with zero model requests.

Only missing predictions caused by an already-failed common preparation may
be filled as misses. Existing predictions are never regenerated or changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from run_attribution import HERE,save
from run_role_study import preparation_failure
from v28_rsi.benchmarks import score_frozen


def finalize(name):
    out=HERE/'studies'/name
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    source=Path(protocol['source']);arms=protocol['arms']
    rows=json.loads((out/'cohort.json').read_text(encoding='utf-8'))['rows']
    recovered=[]
    for row in rows:
        folder=out/row['dataset']/row['case_id']
        missing=[arm for arm in arms if not (folder/(arm+'.json')).exists()]
        if missing:
            src=source/row['dataset']/row['case_id']
            retained=json.loads((src/'legacy.json').read_text(encoding='utf-8'))
            if (src/'checkpoint.json').exists() and retained.get('decision') is not None:
                raise ValueError('Missing prediction with a valid source checkpoint: no automatic replacement')
            if row['dataset']=='repair':raise ValueError('Do not backfill unexecuted repairs')
            preparation_failure(folder,missing,src,retained)
            recovered.append({'case':row['case_id'],'arms':missing,'as':'common preparation failure / score miss'})
    frozen={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in out.rglob('*.json') if f.stem in arms}
    if len(frozen)!=len(rows)*len(arms):raise ValueError('Incomplete accounting')
    manifest=out/'PREDICTIONS_FROZEN.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=frozen:raise ValueError('Previously frozen prediction changed')
    else:save(manifest,frozen)
    scores=[]
    for row in rows:
        folder=out/row['dataset']/row['case_id']
        for arm in arms:
            d=json.loads((folder/(arm+'.json')).read_text(encoding='utf-8'))
            if row['dataset']=='repair':
                outcome=(d.get('best') or {}).get('outcome',{})
                score={'success':bool(outcome.get('success')),'absolute_error':outcome.get('absolute_error')}
            else:score=score_frozen(row,d,json.loads((folder/'metadata.json').read_text(encoding='utf-8')),trail_native=protocol.get('args',{}).get('trail_native',False))
            scores.append({'dataset':row['dataset'],'case_id':row['case_id'],'arm':arm,'score':score,
                'new_calls':d.get('new_calls',0),'new_tokens':d.get('new_tokens',0),
                'total_stage_calls':d.get('total_stage_calls',0),'total_stage_tokens':d.get('total_stage_tokens',0),
                'adopted':len(d.get('adopted',[])),
                'meta_gains':sum(t['new_meta_measured_gain'] for t in d.get('meta_continuation_probes',[])),
                'source_preparation_failed':d.get('source_preparation_failed',False)})
    save(out/'scores.json',scores)
    save(out/'SCORING_RECOVERY.json',{'model_calls':0,'recovered':recovered,
         'rule':'Retain failed preparation in denominators; existing actual predictions unchanged.'})
    return {'run':name,'predictions':len(scores),'common_failures':recovered}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    print(json.dumps(finalize(args.run),ensure_ascii=False))
