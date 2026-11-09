"""Join frozen scores with actual discriminating receipts and measured lineage."""
import argparse
from collections import Counter
import hashlib
import json

from run_attribution import HERE, save
from v28_rsi.trail_native import summarize_native


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(run):
    root=HERE/'studies'/run
    scores=read(root/'scores.json')
    frozen=read(root/'PREDICTIONS_FROZEN.json')
    rows=[]
    for score in scores:
        path=root/score['dataset']/score['case_id']/(score['arm']+'.json')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=frozen[str(path.relative_to(root))]:
            raise ValueError(f'Frozen prediction changed: {path}')
        data=json.loads(raw)
        actions=Counter()
        sources=Counter()
        for r in data.get('records',[]):
            if r['stage']=='action_contrast':
                delta=r['receipt'].get('goal_deficit_reduction')
                label='inconclusive' if delta is None else 'reduced' if delta>0 else 'increased' if delta<0 else 'unchanged'
                actions[label]+=1
            if r['stage']=='source_contrast':
                sources[r['receipt']['status']]+=1
        rows.append(dict(score,action_contrasts=dict(actions),source_contrasts=dict(sources),
                         identical_code_control_probes=sum('allocation_control_discarded_edit' in u
                                                           for u in data.get('updates',[])),
                         child_only_contrasts=sum(u.get('child_only_discriminating_receipts',0)
                                                  for u in data.get('updates',[])),
                         neutral_children=len(data.get('neutral_explorations',[])),
                         error=data.get('execution_error') or data.get('error_type'),
                         replays=data.get('replays',0)))
    summary={}
    for dataset,arm in dict.fromkeys((r['dataset'],r['arm']) for r in rows):
        group=[r for r in rows if (r['dataset'],r['arm'])==(dataset,arm)]
        n=len(group)
        aggregate={'n':n,'scores':{k:sum(r['score'].get(k) is True for r in group)
            for k in ('success','agent','step','joint','all','primary_span_hit') if any(k in r['score'] for r in group)}}
        for field in ('action_contrasts','source_contrasts'):
            total=Counter()
            for row in group:total.update(row[field])
            aggregate[field]=dict(total)
        for field in ('new_calls','new_tokens','logical_stage_calls','logical_stage_tokens','replays',
                      'child_only_contrasts','identical_code_control_probes','adopted','meta_gains'):
            aggregate[field]=sum(r[field] for r in group)
        native=[r['score']['trail_native'] for r in group if 'trail_native' in r['score']]
        if native:aggregate['trail_native']=summarize_native(native)
        summary[f'{dataset}/{arm}']=aggregate
    result={'run':run,'summary':summary,'rows':rows,'scope':'Frozen development results with conditional identical-request coupling. Exact source citation is not gold and a replay marginal effect is local to its ordered context.'}
    save(root/'DISCRIMINATING_FEEDBACK_AUDIT.json',result)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    print(json.dumps(audit(parser.parse_args().run),ensure_ascii=False))
